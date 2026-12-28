"""Aggregate run summaries into one table (mean ± std over seeds).

    python analysis/summarize.py [results/runs]
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


def load(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(root.iterdir()):
        sf = d / "summary.json"
        if not sf.exists():
            continue
        s = json.loads(sf.read_text())
        c = json.loads((d / "config.json").read_text())
        rows.append({
            "name": d.name,
            "group": re.sub(r"_s\d+$", "", d.name),
            "dataset": c["dataset"], "level": c["level"], "method": c["method"],
            "ib_impl": c["ib_impl"] if c["method"] in ("infobatch", "classaware") else "",
            "prune_ratio": c["prune_ratio"] if c["method"] in ("infobatch", "classaware") else None,
            "drop_last": c["drop_last"], "cudnn_benchmark": c["cudnn_benchmark"],
            "epochs": c["epochs"], "seed": c["seed"],
            "sample_frac": s["sample_fraction"],
            "train_s": s["total_train_s"],
            "energy_kj": (s["total_energy_j"] or 0) / 1e3,
            "acc": s["final_test_acc"] * 100,
            "worst_cls": s["final_worst_class_acc"] * 100,
        })
    return pd.DataFrame(rows)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
    df = load(root)
    g = df.groupby("group").agg(
        n=("seed", "count"),
        samples=("sample_frac", "mean"),
        train_s=("train_s", "mean"), train_sd=("train_s", "std"),
        energy_kj=("energy_kj", "mean"),
        acc=("acc", "mean"), acc_sd=("acc", "std"),
        worst=("worst_cls", "mean"),
    )
    pd.set_option("display.width", 200)
    print(g.round(3).to_string())
    df.to_csv(root / "all_runs.csv", index=False)


if __name__ == "__main__":
    main()
