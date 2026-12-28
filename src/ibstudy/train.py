"""Train one configuration and log per-epoch cost and accuracy.

Usage:
    python -m ibstudy.train [--config configs/x.yaml] key=value ...

Outputs in <out_dir>/<name>/:
    config.json, epochs.jsonl (one row per epoch), summary.json, samples.npz
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import Config, dump_config, load_config
from .data import CPULoaderPipeline, GPUResidentPipeline, load_raw, normalized_tensor
from .models import build_model
from .power import GPUMonitor
from .pruning import build_pruner
from .schedule import OneCycle


def sync():
    torch.cuda.synchronize()


def preheat(seconds: float) -> None:
    """Keep the GPU busy so a laptop reaches its sustained (thermally limited) clock before timing."""
    if seconds <= 0:
        return
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(20):
            a = (a @ a).clamp_(-1, 1)
        sync()
    del a
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate(model, x, y, num_classes, bs, amp):
    model.eval()
    preds, losses = [], []
    for s in range(0, x.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(x[s:s + bs])
        preds.append(out.argmax(1))
        losses.append(nn.functional.cross_entropy(out.float(), y[s:s + bs], reduction="none"))
    pred = torch.cat(preds)
    loss = torch.cat(losses)
    correct = (pred == y)
    per_class = torch.bincount(y[correct], minlength=num_classes).float() / torch.bincount(y, minlength=num_classes).float()
    return correct.float().mean().item(), per_class.cpu().tolist(), loss


def run(cfg: Config) -> dict:
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.json")
    (out / "epochs.jsonl").write_text("")

    t_setup0 = time.perf_counter()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    device = torch.device("cuda")

    raw = load_raw(cfg.dataset, cfg.data_root, cfg.imbalance)
    n_train = len(raw.train_y)
    if cfg.data_on_gpu:
        pipe = GPUResidentPipeline(raw, cfg.batch_size, cfg.drop_last, cfg.channels_last, device, cfg.seed)
    else:
        pipe = CPULoaderPipeline(raw, cfg.batch_size, cfg.num_workers, cfg.drop_last, cfg.channels_last, device)

    model = build_model(cfg.model, raw.num_classes).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    train_model = torch.compile(model) if cfg.compile else model

    opt = torch.optim.SGD(model.parameters(), lr=cfg.max_lr / cfg.div_factor, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    sched = OneCycle(opt, cfg.max_lr, cfg.epochs, cfg.div_factor, cfg.final_div, cfg.pct_start)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing, reduction="none")

    labels = torch.from_numpy(raw.train_y)
    pruner = build_pruner(cfg, labels, raw.num_classes, device)

    test_x = normalized_tensor(raw.test_x, raw.mean, raw.std, device, cfg.channels_last)
    test_y = torch.from_numpy(raw.test_y).to(device)

    mon = GPUMonitor(cfg.power_interval_s).start()
    preheat(cfg.preheat_s)
    sync()
    setup_s = time.perf_counter() - t_setup0 - cfg.preheat_s

    rows = []
    total_samples = 0
    for epoch in range(cfg.epochs):
        sync()
        t0 = time.perf_counter()
        indices = pruner.plan(epoch)
        sync()
        t_plan = time.perf_counter() - t0

        n_ep = indices.numel()
        steps = n_ep // cfg.batch_size if cfg.drop_last else math.ceil(n_ep / cfg.batch_size)
        model.train()
        loss_acc = torch.zeros((), device=device)
        correct_acc = torch.zeros((), device=device, dtype=torch.long)
        loss_host, correct_host, seen = 0.0, 0, 0
        data_wait = 0.0

        e0 = mon.energy_j()
        t1 = time.perf_counter()
        it = iter(pipe.epoch_batches(indices))
        step = 0
        while True:
            tw = time.perf_counter()
            try:
                x, y, idx = next(it)
            except StopIteration:
                break
            data_wait += time.perf_counter() - tw

            sched.set(epoch, step, steps)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.amp):
                logits = train_model(x)
                per_sample = criterion(logits, y)
            loss = pruner.loss(idx, per_sample)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            b = y.numel()
            seen += b
            if cfg.sync_every_step:
                loss_host += loss.item() * b
                correct_host += (logits.argmax(1) == y).sum().item()
            else:
                loss_acc += loss.detach() * b
                correct_acc += (logits.argmax(1) == y).sum()
            step += 1
        sync()
        t_train = time.perf_counter() - t1
        e1 = mon.energy_j()
        t_end_train = time.perf_counter()
        total_samples += seen

        if not cfg.sync_every_step:
            loss_host, correct_host = loss_acc.item(), correct_acc.item()

        row = {
            "epoch": epoch,
            "samples": seen,
            "steps": step,
            "keep_frac": seen / n_train,
            "plan_s": t_plan,
            "train_s": t_train,
            "data_wait_s": data_wait,
            "train_loss": loss_host / max(seen, 1),
            "train_acc": correct_host / max(seen, 1),
            # The NVML energy counter is unreliable under WSL2 (reported ~1900 W for a 66 W load),
            # so energy is integrated from sampled power; the raw counter delta is kept for reference.
            "energy_j_nvml_counter": (e1 - e0) if e0 is not None else None,
        }
        row.update(mon.window(t1, t_end_train))
        row["energy_j"] = row.get("energy_j_integrated")

        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            sync()
            t2 = time.perf_counter()
            acc, per_class, _ = evaluate(model, test_x, test_y, raw.num_classes, cfg.eval_batch_size, cfg.amp)
            row["eval_s"] = time.perf_counter() - t2
            row["test_acc"] = acc
            row["per_class_acc"] = per_class
            row["worst_class_acc"] = min(per_class)
        rows.append(row)
        with open(out / "epochs.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{cfg.name}] ep {epoch:3d} keep {row['keep_frac']:.3f} train {t_train:6.2f}s "
              f"wait {data_wait:5.2f}s plan {t_plan*1e3:6.1f}ms "
              f"E {row['energy_j'] or 0:7.1f}J {row.get('sm_clock_mhz_mean', 0):5.0f}MHz "
              f"acc {row.get('test_acc', float('nan')):.4f}", flush=True)

    mon.stop()

    # per-sample statistics for the complexity analysis (no augmentation)
    if cfg.save_sample_stats:
        train_x = normalized_tensor(raw.train_x, raw.mean, raw.std, device, cfg.channels_last)
        _, _, train_loss = evaluate(model, train_x, torch.from_numpy(raw.train_y).to(device),
                                    raw.num_classes, cfg.eval_batch_size, cfg.amp)
        extra = {}
        if hasattr(pruner, "scores"):
            extra["ib_scores"] = pruner.scores.detach().cpu().numpy()
        np.savez_compressed(out / "samples.npz", labels=raw.train_y,
                            prune_count=pruner.prune_count.cpu().numpy(),
                            final_loss=train_loss.cpu().numpy(), **extra)

    train_times = [r["train_s"] for r in rows]
    steady = float(np.median(train_times[1:])) if len(train_times) > 1 else train_times[0]
    energies = [r["energy_j"] for r in rows if r["energy_j"] is not None]
    dynamo = {}
    if cfg.compile:
        from torch._dynamo.utils import counters
        dynamo = {k: dict(v) for k, v in counters.items() if k in ("stats", "recompiles")}
    summary = {
        "name": cfg.name,
        "setup_s": setup_s,
        "total_train_s": sum(train_times),
        "total_plan_s": sum(r["plan_s"] for r in rows),
        "total_eval_s": sum(r.get("eval_s", 0.0) for r in rows),
        "total_data_wait_s": sum(r["data_wait_s"] for r in rows),
        "first_epoch_s": train_times[0],
        "steady_epoch_median_s": steady,
        "warmup_overhead_s": train_times[0] - steady,
        "total_samples": total_samples,
        "full_samples": n_train * cfg.epochs,
        "sample_fraction": total_samples / (n_train * cfg.epochs),
        "total_energy_j": sum(energies) if energies else None,
        "final_test_acc": rows[-1].get("test_acc"),
        "best_test_acc": max(r.get("test_acc", 0) for r in rows),
        "final_worst_class_acc": rows[-1].get("worst_class_acc"),
        "dynamo": dynamo,
        "env": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "platform": platform.platform(),
            **mon.device_info(),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{cfg.name}] done: train {summary['total_train_s']:.1f}s, samples {summary['sample_fraction']:.3f}, "
          f"acc {summary['final_test_acc']:.4f}", flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("overrides", nargs="*", help="key=value")
    a = p.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    run(cfg)


if __name__ == "__main__":
    sys.exit(main())
