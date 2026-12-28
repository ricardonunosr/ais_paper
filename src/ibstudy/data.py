"""CIFAR data: raw tensors, long-tailed subsets, and the two training input pipelines.

Both pipelines expose the same interface:
    pipe.epoch_batches(indices) -> iterator of (x, y, idx), all on the GPU
where `indices` is the (possibly pruned, already shuffled) list of sample ids for the epoch.

- CPULoaderPipeline: standard torch DataLoader + torchvision PIL transforms (levels L0/L1)
- GPUResidentPipeline: whole uint8 dataset in GPU memory, crop/flip/normalize on GPU (L2/L3)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


@dataclass
class RawData:
    train_x: np.ndarray  # (N, 32, 32, 3) uint8
    train_y: np.ndarray  # (N,) int64
    test_x: np.ndarray
    test_y: np.ndarray
    num_classes: int
    mean: tuple
    std: tuple


def long_tail_indices(labels: np.ndarray, num_classes: int, imbalance: float, seed: int = 0) -> np.ndarray:
    """Exponential long-tail profile of Cui et al. (2019): n_c = n_max * imbalance^(-c/(C-1)).

    Uses a fixed seed so every run sees the same subset regardless of the training seed.
    """
    rng = np.random.default_rng(seed)
    n_max = np.bincount(labels, minlength=num_classes).max()
    keep = []
    for c in range(num_classes):
        n_c = int(n_max * imbalance ** (-c / (num_classes - 1)))
        idx = np.where(labels == c)[0]
        keep.append(rng.permutation(idx)[:n_c])
    return np.sort(np.concatenate(keep))


def load_raw(name: str, root: str, imbalance: float = 100.0) -> RawData:
    base = "cifar100" if name == "cifar100" else "cifar10"
    cls = torchvision.datasets.CIFAR100 if base == "cifar100" else torchvision.datasets.CIFAR10
    tr = cls(root=root, train=True, download=True)
    te = cls(root=root, train=False, download=True)
    tx, ty = tr.data, np.asarray(tr.targets, dtype=np.int64)
    num_classes = 100 if base == "cifar100" else 10
    if name == "cifar10lt":
        keep = long_tail_indices(ty, num_classes, imbalance)
        tx, ty = tx[keep], ty[keep]
    mean, std = STATS[base]
    return RawData(tx, ty, te.data, np.asarray(te.targets, dtype=np.int64), num_classes, mean, std)


# ---------------------------------------------------------------- CPU pipeline (L0/L1)


class IndexedCIFAR(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, transform):
        self.x, self.y, self.transform = x, y, transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.transform(Image.fromarray(self.x[i]))
        return img, int(self.y[i]), i


class SettableSampler(Sampler):
    """Sampler whose index list is replaced every epoch (lives in the main process)."""

    def __init__(self):
        self.indices: list[int] = []

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


class CPULoaderPipeline:
    def __init__(self, raw: RawData, batch_size: int, num_workers: int, drop_last: bool,
                 channels_last: bool, device: torch.device):
        tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(raw.mean, raw.std),
        ])
        self.sampler = SettableSampler()
        self.loader = DataLoader(
            IndexedCIFAR(raw.train_x, raw.train_y, tf),
            batch_size=batch_size,
            sampler=self.sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=drop_last,
            persistent_workers=num_workers > 0,
        )
        self.channels_last = channels_last
        self.device = device

    def epoch_batches(self, indices: torch.Tensor):
        self.sampler.indices = indices.tolist()
        mf = torch.channels_last if self.channels_last else torch.contiguous_format
        for x, y, idx in self.loader:
            yield (x.to(self.device, non_blocking=True).contiguous(memory_format=mf),
                   y.to(self.device, non_blocking=True),
                   idx.to(self.device, non_blocking=True))


# ---------------------------------------------------------------- GPU pipeline (L2/L3)


class GPUResidentPipeline:
    PAD = 4

    def __init__(self, raw: RawData, batch_size: int, drop_last: bool, channels_last: bool,
                 device: torch.device, seed: int):
        x = torch.from_numpy(raw.train_x).to(device).permute(0, 3, 1, 2)  # N,3,32,32 uint8
        padded = torch.nn.functional.pad(x.float(), (self.PAD,) * 4, mode="reflect")
        self.x = padded.to(torch.uint8).contiguous()  # N,3,40,40
        self.y = torch.from_numpy(raw.train_y).to(device)
        self.mean = torch.tensor(raw.mean, device=device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(raw.std, device=device).view(1, 3, 1, 1) * 255
        self.bs, self.drop_last = batch_size, drop_last
        self.channels_last = channels_last
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(seed)
        self.ar = torch.arange(32, device=device)
        self.device = device

    def _augment(self, idx: torch.Tensor) -> torch.Tensor:
        b = idx.numel()
        imgs = self.x[idx]  # B,3,40,40
        dy = torch.randint(0, 2 * self.PAD + 1, (b,), device=self.device, generator=self.gen)
        dx = torch.randint(0, 2 * self.PAD + 1, (b,), device=self.device, generator=self.gen)
        rows = (dy[:, None] + self.ar).view(b, 1, 32, 1).expand(b, 3, 32, 40)
        imgs = imgs.gather(2, rows)  # B,3,32,40
        cols = (dx[:, None] + self.ar).view(b, 1, 1, 32).expand(b, 3, 32, 32)
        imgs = imgs.gather(3, cols)  # B,3,32,32
        flip = torch.rand(b, device=self.device, generator=self.gen) < 0.5
        imgs = torch.where(flip.view(b, 1, 1, 1), imgs.flip(3), imgs)
        out = (imgs.float() - self.mean) / self.std
        if self.channels_last:
            out = out.contiguous(memory_format=torch.channels_last)
        return out

    def epoch_batches(self, indices: torch.Tensor):
        indices = indices.to(self.device, non_blocking=True)
        n = indices.numel()
        stop = (n // self.bs) * self.bs if self.drop_last else n
        for s in range(0, stop, self.bs):
            idx = indices[s:s + self.bs]
            yield self._augment(idx), self.y[idx], idx


# ---------------------------------------------------------------- evaluation tensors


def normalized_tensor(x: np.ndarray, mean, std, device, channels_last: bool) -> torch.Tensor:
    t = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float().div_(255)
    t = (t - torch.tensor(mean, device=device).view(1, 3, 1, 1)) / torch.tensor(std, device=device).view(1, 3, 1, 1)
    return t.contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
