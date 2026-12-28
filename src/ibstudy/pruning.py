"""Per-epoch sample selection (pruning) policies.

Every pruner exposes:
    plan(epoch) -> LongTensor of shuffled sample ids to train on this epoch
    loss(idx, per_sample_loss) -> scalar training loss (applies rescaling, records scores)

InfoBatch follows the official implementation (NUS-HPC-AI-Lab/InfoBatch, infobatch.py):
scores start at 3, a sample is "well learned" if its last seen loss is below the mean score,
a random keep_ratio share of well-learned samples is kept and their loss is scaled by
1/keep_ratio, and pruning stops after delta * epochs (annealing with full data).

Two implementations of the same algorithm:
- "official": scores on CPU, copied from the GPU every step (a host sync per step), as upstream
- "gpu": scores stay on the GPU, no per-step host sync (one sync per epoch in plan())
"""

from __future__ import annotations

import numpy as np
import torch


class Pruner:
    def __init__(self, labels: torch.Tensor, num_classes: int, epochs: int, delta: float,
                 seed: int, device: torch.device):
        self.n = labels.numel()
        self.labels = labels.to(device)
        self.num_classes = num_classes
        self.epochs = epochs
        self.stop_prune = epochs * delta
        self.seed = seed
        self.device = device
        self.prune_count = torch.zeros(self.n, dtype=torch.int32, device=device)

    def _gen(self, epoch: int) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed * 100003 + epoch)
        return g

    def pruning_active(self, epoch: int) -> bool:
        # Same condition as the official IBSampler (prunes while epoch <= epochs * delta).
        return epoch <= self.stop_prune

    def _record_kept(self, kept: torch.Tensor) -> None:
        mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        mask[kept.to(self.device)] = False
        self.prune_count += mask.int()

    def plan(self, epoch: int) -> torch.Tensor:
        return torch.randperm(self.n, generator=self._gen(epoch))

    def loss(self, idx: torch.Tensor, per_sample: torch.Tensor) -> torch.Tensor:
        return per_sample.mean()


class FullData(Pruner):
    pass


class RandomDynamic(Pruner):
    """Drops a uniformly random `prune_frac` of the dataset every epoch (no rescaling)."""

    def __init__(self, *a, prune_frac: float, **kw):
        super().__init__(*a, **kw)
        self.prune_frac = prune_frac

    def plan(self, epoch):
        g = self._gen(epoch)
        perm = torch.randperm(self.n, generator=g)
        if self.pruning_active(epoch):
            perm = perm[: int(round(self.n * (1 - self.prune_frac)))]
            self._record_kept(perm)
        return perm


class InfoBatchOfficial(Pruner):
    """Line-by-line port of the upstream logic, including CPU-side scores."""

    def __init__(self, *a, prune_ratio: float, **kw):
        super().__init__(*a, **kw)
        self.keep_ratio = min(1.0, max(0.1, 1.0 - prune_ratio))
        self.scores = torch.ones(self.n) * 3
        self.weights = torch.ones(self.n)
        self._reset_done = False

    def plan(self, epoch):
        rng = np.random.default_rng(self.seed * 100003 + epoch)
        if not self.pruning_active(epoch):
            if not self._reset_done:
                self.weights[:] = 1
                self._reset_done = True
            idx = np.arange(self.n)
            rng.shuffle(idx)
            return torch.from_numpy(idx)
        well = (self.scores < self.scores.mean()).numpy()
        well_idx = np.where(well)[0]
        remained = np.where(~well)[0].tolist()
        selected = rng.choice(well_idx, int(self.keep_ratio * len(well_idx)), replace=False)
        self.weights[:] = 1
        if len(selected) > 0:
            self.weights[selected] = 1 / self.keep_ratio
            remained.extend(selected.tolist())
        idx = np.asarray(remained)
        rng.shuffle(idx)
        kept = torch.from_numpy(idx)
        self._record_kept(kept)
        return kept

    def loss(self, idx, per_sample):
        idx_cpu = idx.cpu()  # host sync, as upstream
        w = self.weights[idx_cpu].to(per_sample.device)
        self.scores[idx_cpu] = per_sample.detach().float().cpu()  # host sync, as upstream
        return (per_sample * w).mean()


class InfoBatchGPU(Pruner):
    """Same algorithm, scores and weights resident on the GPU; no per-step host sync."""

    def __init__(self, *a, prune_ratio: float, **kw):
        super().__init__(*a, **kw)
        self.keep_ratio = min(1.0, max(0.1, 1.0 - prune_ratio))
        self.scores = torch.full((self.n,), 3.0, device=self.device)
        self.weights = torch.ones(self.n, device=self.device)
        self._reset_done = False

    def _well_learned(self) -> torch.Tensor:
        return self.scores < self.scores.mean()

    def plan(self, epoch):
        g = self._gen(epoch)
        if not self.pruning_active(epoch):
            if not self._reset_done:
                self.weights.fill_(1)
                self._reset_done = True
            return torch.randperm(self.n, generator=g)
        well = self._well_learned().cpu()  # one sync per epoch
        well_idx = torch.nonzero(well).squeeze(1)
        remained = torch.nonzero(~well).squeeze(1)
        n_keep = int(self.keep_ratio * well_idx.numel())
        selected = well_idx[torch.randperm(well_idx.numel(), generator=g)[:n_keep]]
        self.weights.fill_(1)
        if n_keep > 0:
            self.weights[selected.to(self.device)] = 1 / self.keep_ratio
        kept = torch.cat([remained, selected])
        kept = kept[torch.randperm(kept.numel(), generator=g)]
        self._record_kept(kept)
        return kept

    def loss(self, idx, per_sample):
        self.scores[idx] = per_sample.detach().float()
        return (per_sample * self.weights[idx]).mean()


class ClassAwareInfoBatch(InfoBatchGPU):
    """Novel variant: "well learned" is relative to the sample's own class mean score,
    so easy majority classes cannot push hard minority-class samples below a global mean."""

    def _well_learned(self):
        sums = torch.zeros(self.num_classes, device=self.device).index_add_(0, self.labels, self.scores)
        counts = torch.bincount(self.labels, minlength=self.num_classes).clamp_min(1)
        class_mean = sums / counts
        return self.scores < class_mean[self.labels]


def build_pruner(cfg, labels: torch.Tensor, num_classes: int, device) -> Pruner:
    common = dict(labels=labels, num_classes=num_classes, epochs=cfg.epochs, delta=cfg.delta,
                  seed=cfg.seed, device=device)
    if cfg.method == "full":
        return FullData(**common)
    if cfg.method == "random":
        return RandomDynamic(**common, prune_frac=cfg.random_prune_frac)
    if cfg.method == "infobatch":
        cls = InfoBatchOfficial if cfg.ib_impl == "official" else InfoBatchGPU
        return cls(**common, prune_ratio=cfg.prune_ratio)
    if cfg.method == "classaware":
        return ClassAwareInfoBatch(**common, prune_ratio=cfg.prune_ratio)
    raise ValueError(f"unknown method {cfg.method}")
