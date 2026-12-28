"""Run configuration: a flat dataclass, loadable from YAML and overridable with key=value."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Cumulative pipeline optimization levels (see PLAN.md).
LEVELS = {
    "L0": dict(data_on_gpu=False, amp=False, channels_last=False, sync_every_step=True, compile=False),
    "L1": dict(data_on_gpu=False, amp=True, channels_last=True, sync_every_step=False, compile=False),
    "L2": dict(data_on_gpu=True, amp=True, channels_last=True, sync_every_step=False, compile=False),
    "L3": dict(data_on_gpu=True, amp=True, channels_last=True, sync_every_step=False, compile=True),
}


@dataclass
class Config:
    # identification
    name: str = ""
    out_dir: str = "results"
    seed: int = 0

    # data
    dataset: str = "cifar10"  # cifar10 | cifar100 | cifar10lt
    data_root: str = "data"
    imbalance: float = 100.0  # only for cifar10lt
    num_workers: int = 4  # CPU loader only

    # model / optimization (defaults follow the official InfoBatch CIFAR example)
    model: str = "resnet18"
    epochs: int = 40
    batch_size: int = 128
    eval_batch_size: int = 1000
    max_lr: float = 0.05
    div_factor: float = 25.0
    final_div: float = 10000.0
    pct_start: float = 0.3
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1

    # pruning method
    method: str = "full"  # full | infobatch | random | classaware
    prune_ratio: float = 0.5  # infobatch r: fraction of well-learned samples dropped
    random_prune_frac: float = 0.3  # random: fraction of the whole dataset dropped per epoch
    delta: float = 0.875  # prune during the first delta * epochs, then anneal with full data
    ib_impl: str = "gpu"  # official (CPU scores, per-step host sync) | gpu (sync-free)

    # pipeline level (preset) and the individual switches it controls
    level: str = "L3"
    data_on_gpu: bool = True
    amp: bool = True
    channels_last: bool = True
    sync_every_step: bool = False
    compile: bool = True
    drop_last: bool = False
    cudnn_benchmark: bool = True

    # measurement
    eval_every: int = 1
    power_interval_s: float = 0.1
    save_sample_stats: bool = True
    preheat_s: float = 0.0  # run a GPU burn first so timing starts at thermal steady state

    extra: dict = field(default_factory=dict)

    def apply_level(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"unknown level {self.level}")
        for k, v in LEVELS[self.level].items():
            setattr(self, k, v)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def auto_name(self) -> str:
        parts = [self.dataset, self.level, self.method]
        if self.method == "infobatch" or self.method == "classaware":
            parts.append(f"r{self.prune_ratio}")
            parts.append(self.ib_impl)
        if self.method == "random":
            parts.append(f"p{self.random_prune_frac}")
        if self.drop_last:
            parts.append("dl")
        if not self.cudnn_benchmark:
            parts.append("nobench")
        parts += [f"e{self.epochs}", f"s{self.seed}"]
        return "_".join(parts)


def _coerce(value: str, current):
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "y")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def load_config(path: str | None = None, overrides: list[str] | None = None) -> Config:
    """Load YAML (optional), apply level preset, then apply explicit overrides.

    Explicit overrides of individual switches (e.g. compile=false) win over the level preset.
    """
    raw: dict = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    kv: dict = {}
    for item in overrides or []:
        k, _, v = item.partition("=")
        kv[k] = v

    cfg = Config()
    level = kv.get("level", raw.get("level", cfg.level))
    cfg.level = level
    cfg.apply_level()
    for k, v in raw.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown config key {k}")
        setattr(cfg, k, v)
    for k, v in kv.items():
        if not hasattr(cfg, k):
            raise KeyError(f"unknown config key {k}")
        setattr(cfg, k, _coerce(v, getattr(cfg, k)))
    if not cfg.name:
        cfg.name = cfg.auto_name()
    return cfg


def dump_config(cfg: Config, path: Path) -> None:
    path.write_text(json.dumps(cfg.to_dict(), indent=2))
