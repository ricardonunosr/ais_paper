"""RQ3: who pays? Per-class accuracy and prune rates on CIFAR-10-LT.

In CIFAR-10-LT class c has n_c = 5000 * 100^(-c/9) training samples, so class 0 is the most
frequent and class 9 the rarest. Groups: many (0-2), medium (3-6), few (7-9).

    python analysis/rq3_classes.py [results/runs]
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"many": [0, 1, 2], "medium": [3, 4, 5, 6], "few": [7, 8, 9]}


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
    rows, prune_rows = [], []
    for d in sorted(root.glob("cifar10lt_*")):
        if not (d / "summary.json").exists():
            continue
        method = re.sub(r"_s\d+$", "", d.name).replace("cifar10lt_L3_", "")
        last = json.loads((d / "epochs.jsonl").read_text().splitlines()[-1])
        pc = np.array(last["per_class_acc"]) * 100
        r = {"method": method, "seed": d.name[-1], "overall": last["test_acc"] * 100,
             "worst": pc.min(), **{g: pc[c].mean() for g, c in GROUPS.items()}}
        r.update({f"c{i}": v for i, v in enumerate(pc)})
        rows.append(r)

        s = np.load(d / "samples.npz")
        cfg = json.loads((d / "config.json").read_text())
        n_prune_epochs = int(np.floor(cfg["epochs"] * cfg["delta"])) + 1
        rate = s["prune_count"] / n_prune_epochs  # fraction of pruning epochs a sample was skipped
        p = {"method": method, "seed": d.name[-1]}
        for c in range(10):
            p[f"c{c}"] = rate[s["labels"] == c].mean() * 100
        prune_rows.append(p)

    acc = pd.DataFrame(rows)
    pr = pd.DataFrame(prune_rows)
    pd.set_option("display.width", 200)
    print("Test accuracy (%) by class group, mean over seeds")
    print(acc.groupby("method")[["overall", "many", "medium", "few", "worst"]].mean().round(2).to_string())
    print("\nStd over seeds")
    print(acc.groupby("method")[["overall", "many", "medium", "few"]].std().round(2).to_string())
    print("\nPer-class test accuracy (%)  [class 0 = most frequent, 9 = rarest]")
    print(acc.groupby("method")[[f"c{i}" for i in range(10)]].mean().round(1).to_string())
    print("\nPrune rate (% of pruning epochs a sample was skipped), per class")
    print(pr.groupby("method")[[f"c{i}" for i in range(10)]].mean().round(1).to_string())
    acc.to_csv(root / "rq3_per_class.csv", index=False)
    pr.to_csv(root / "rq3_prune_rates.csv", index=False)


if __name__ == "__main__":
    main()
