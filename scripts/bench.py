"""Quick speed benchmark: steady-state seconds/epoch for each pipeline level and method.

Each configuration runs in its own process (clean torch.compile / cuDNN caches) after a GPU
pre-heat, so every configuration is timed at the laptop's sustained (thermally limited) clock.
Epoch 0 (cuDNN autotune, compile) is excluded from the steady-state numbers.

    python scripts/bench.py --epochs 5 --preheat 60
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

CONFIGS = [
    ["level=L0", "method=full", "num_workers=0"],
    ["level=L0", "method=full"],
    ["level=L1", "method=full"],
    ["level=L2", "method=full"],
    ["level=L3", "method=full"],
    ["level=L0", "method=infobatch", "ib_impl=official"],
    ["level=L3", "method=infobatch", "ib_impl=official"],
    ["level=L3", "method=infobatch", "ib_impl=gpu"],
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--preheat", type=float, default=60)
    p.add_argument("--out", default="results/bench")
    a = p.parse_args()

    rows = []
    for i, c in enumerate(CONFIGS):
        args = c + [f"epochs={a.epochs}", f"out_dir={a.out}", "save_sample_stats=false",
                    "eval_every=1000", f"preheat_s={a.preheat}", f"name=bench{i}_" + "_".join(x.split('=')[1] for x in c)]
        print(">>", " ".join(args), flush=True)
        r = subprocess.run([sys.executable, "-m", "ibstudy.train", *args], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stderr[-3000:])
            continue
        name = args[-1].split("=", 1)[1]
        epochs = [json.loads(l) for l in (Path(a.out) / name / "epochs.jsonl").read_text().splitlines()]
        steady = epochs[1:]
        n = len(steady)
        s_per_50k = sum(e["train_s"] for e in steady) / sum(e["samples"] for e in steady) * 50000
        rows.append(dict(
            name=name,
            first=epochs[0]["train_s"],
            s_per_50k=s_per_50k,
            keep=sum(e["samples"] for e in steady) / (50000 * n),
            epoch_s=sum(e["train_s"] for e in steady) / n,
            wait=sum(e["data_wait_s"] for e in steady) / n,
            watt=sum(e.get("power_w_mean", 0) for e in steady) / n,
            mhz=sum(e.get("sm_clock_mhz_mean", 0) for e in steady) / n,
            j_per_50k=sum(e["energy_j"] or 0 for e in steady) / sum(e["samples"] for e in steady) * 50000,
        ))
        print("   " + json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}), flush=True)

    hdr = f"{'config':42s} {'1st':>6s} {'keep':>5s} {'ep(s)':>6s} {'s/50k':>6s} {'J/50k':>6s} {'wait':>5s} {'W':>5s} {'MHz':>5s}"
    print("\n" + hdr)
    for r in rows:
        print(f"{r['name']:42s} {r['first']:6.1f} {r['keep']:5.2f} {r['epoch_s']:6.2f} {r['s_per_50k']:6.2f} "
              f"{r['j_per_50k']:6.0f} {r['wait']:5.2f} {r['watt']:5.1f} {r['mhz']:5.0f}")
    Path(a.out, "bench_table.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
