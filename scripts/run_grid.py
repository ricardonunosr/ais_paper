"""Run a named experiment grid, resumable and in randomized (interleaved) order.

    python scripts/run_grid.py tierA            # run everything not yet done
    python scripts/run_grid.py tierA --list     # show runs and status
    python scripts/run_grid.py tierA --dry      # print commands only

Matched-budget runs reference another run with "auto:<run name>" values:
  epochs=auto:<ref>             full data, epochs = round(ref sample_fraction * ref epochs)
  random_prune_frac=auto:<ref>  random pruning, same total samples as the ref run
Runs whose reference is not finished yet are deferred to the end of the queue.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ibstudy.config import load_config  # noqa: E402

EPOCHS = 40
SEEDS = [0, 1, 2]
SEEDS_B = [0, 1, 2, 3, 4]
RATIOS = [0.3, 0.5, 0.7]


def ib_name(ds, level, r, impl, seed, epochs=EPOCHS, dl=True):
    return f"{ds}_{level}_infobatch_r{r}_{impl}{'_dl' if dl else ''}_e{epochs}_s{seed}"


def grid_tierA():
    """CIFAR-10.

    RQ2 (accuracy/time trade-off): L3 with shape-stable batches (drop_last) so that every method
    is timed without the cuDNN re-autotuning penalty; 3 seeds.
    RQ1 (level sweep): default settings (drop_last=False), where variable epoch sizes create a new
    tail-batch shape every pruned epoch; plus the shape-stable fix and a cudnn.benchmark=False
    ablation; official vs sync-free InfoBatch.
    """
    runs = []
    for s in SEEDS:
        runs.append(["level=L3", "method=full", "drop_last=true", f"seed={s}"])
        for r in RATIOS:
            runs.append(["level=L3", "method=infobatch", f"prune_ratio={r}", "drop_last=true", f"seed={s}"])
        ref = ib_name("cifar10", "L3", 0.5, "gpu", s)
        runs.append(["level=L3", "method=random", f"random_prune_frac=auto:{ref}", "drop_last=true", f"seed={s}",
                     f"name=cifar10_L3_random_matched-r0.5_dl_e{EPOCHS}_s{s}"])
        runs.append(["level=L3", "method=full", f"epochs=auto:{ref}", "drop_last=true", f"seed={s}",
                     f"name=cifar10_L3_full_matched-r0.5_dl_s{s}"])
    for lvl in ["L0", "L1", "L2", "L3"]:
        runs.append([f"level={lvl}", "method=full", "seed=0"])
        runs.append([f"level={lvl}", "method=infobatch", "prune_ratio=0.5", "ib_impl=official", "seed=0"])
        runs.append([f"level={lvl}", "method=infobatch", "prune_ratio=0.5", "ib_impl=gpu", "seed=0"])
        if lvl != "L3":  # L3 + drop_last + gpu impl is already in the seeded runs above
            runs.append([f"level={lvl}", "method=infobatch", "prune_ratio=0.5", "ib_impl=gpu",
                         "drop_last=true", "seed=0"])
    runs.append(["level=L3", "method=infobatch", "prune_ratio=0.5", "cudnn_benchmark=false", "seed=0"])
    runs.append(["level=L3", "method=full", "cudnn_benchmark=false", "seed=0"])
    return runs


def grid_tierB():
    """CIFAR-10-LT (imbalance 100). RQ3+RQ4: who pays, class-aware variant.

    5 seeds (rare-class accuracy is noisy) and the same budget-matched baselines as tier A.
    """
    runs = []
    for s in SEEDS_B:
        base = ["dataset=cifar10lt", "level=L3", "drop_last=true", f"seed={s}"]
        runs.append(base + ["method=full"])
        runs.append(base + ["method=infobatch", "prune_ratio=0.5"])
        runs.append(base + ["method=classaware", "prune_ratio=0.5"])
        ref = ib_name("cifar10lt", "L3", 0.5, "gpu", s)
        runs.append(base + ["method=random", f"random_prune_frac=auto:{ref}",
                            f"name=cifar10lt_L3_random_matched-r0.5_dl_e{EPOCHS}_s{s}"])
        runs.append(base + ["method=full", f"epochs=auto:{ref}", f"name=cifar10lt_L3_full_matched-r0.5_dl_s{s}"])
    return runs


GRIDS = {"tierA": grid_tierA, "tierB": grid_tierB}


def resolve_auto(args: list[str], out_dir: Path) -> list[str] | None:
    """Replace auto:<ref> values; return None if the reference run isn't finished."""
    resolved = []
    for a in args:
        k, _, v = a.partition("=")
        if not v.startswith("auto:"):
            resolved.append(a)
            continue
        ref = out_dir / v[5:] / "summary.json"
        cfgf = out_dir / v[5:] / "config.json"
        if not ref.exists():
            return None
        frac = json.loads(ref.read_text())["sample_fraction"]
        rc = json.loads(cfgf.read_text())
        if k == "epochs":
            resolved.append(f"epochs={max(1, round(frac * rc['epochs']))}")
        elif k == "random_prune_frac":
            e = rc["epochs"]
            n_prune = math.floor(e * rc["delta"]) + 1  # epochs with pruning active (epoch <= e*delta)
            n_full = e - n_prune
            p = 1 - (frac * e - n_full) / n_prune
            resolved.append(f"random_prune_frac={p:.4f}")
        else:
            raise ValueError(f"auto not supported for {k}")
    return resolved


def run_name(args: list[str]) -> str:
    clean = [a if "auto:" not in a else a.split("=")[0] + "=0" for a in args]
    return load_config(None, clean).name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("grid", choices=GRIDS)
    p.add_argument("--out", default="results/runs")
    p.add_argument("--preheat", type=float, default=30)
    p.add_argument("--shuffle-seed", type=int, default=1234)
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--only", default="", help="substring filter on run name")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in GRIDS[a.grid]() if a.only in run_name(r)]
    random.Random(a.shuffle_seed).shuffle(runs)

    if a.list:
        for r in runs:
            n = run_name(r)
            st = "done" if (out / n / "summary.json").exists() else "todo"
            print(f"{st:5s} {n}")
        return

    queue = [r for r in runs if not (out / run_name(r) / "summary.json").exists()]
    log = open(out / f"grid_{a.grid}.log", "a")
    stalled = 0
    while queue:
        r = queue.pop(0)
        args = resolve_auto(r, out)
        if args is None:
            queue.append(r)
            stalled += 1
            if stalled > len(queue):
                print("remaining runs wait for references that will not finish:", [run_name(x) for x in queue])
                break
            continue
        stalled = 0
        args = args + [f"out_dir={out}", f"preheat_s={a.preheat}"]
        cmd = [sys.executable, "-m", "ibstudy.train", *args]
        print(f"[{time.strftime('%H:%M:%S')}] {len(queue)} left | {' '.join(args)}", flush=True)
        if a.dry:
            continue
        t0 = time.time()
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        status = "ok" if res.returncode == 0 else f"FAIL({res.returncode})"
        log.write(json.dumps({"time": time.strftime("%F %T"), "args": args, "status": status,
                              "wall_s": round(time.time() - t0, 1)}) + "\n")
        log.flush()
        tail = res.stdout.strip().splitlines()[-1:] if res.returncode == 0 else res.stderr.strip().splitlines()[-5:]
        print(f"    {status} in {time.time() - t0:.0f}s: {' | '.join(tail)}", flush=True)


if __name__ == "__main__":
    main()
