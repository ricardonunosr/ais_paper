"""Water and carbon footprint of the training runs, and what pruning saves.

Method (Li et al., "Making AI Less 'Thirsty'", arXiv:2304.03271, Sec. 3.1):

    water_L  = E_kWh * (WUE_onsite + PUE * EWIF_offsite)       (water *consumption*)
    co2_g    = E_kWh * PUE * carbon_intensity

E is the measured GPU energy of training (integrated NVML power, eval excluded). It does not
include CPU, memory or the rest of the laptop, so absolute values are lower bounds; relative
savings are what matter.

Scenarios
---------
- laptop_PT: this laptop on the Portuguese grid. Air cooled, so no on-site water and PUE = 1.
  Portugal has no EWIF in Li et al.'s table; we bracket it with their lowest European value
  (Ireland, 1.476 L/kWh) and the US average (3.142 L/kWh), and report the midpoint and range.
- dc_US_avg / dc_Arizona / dc_Ireland: Microsoft data-centre PUE, on-site WUE and off-site EWIF
  from Li et al., Table 1 (US average; hottest/most water-intensive; least water-intensive).
Carbon intensity (life-cycle, Ember 2025 yearly data, CC BY 4.0): Portugal 128 g/kWh,
United States 384 g/kWh (used for all US sites); Ireland left out (no value collected).

Projection: Patterson et al. (2021), Table 4, estimate 1,287 MWh of facility energy for GPT-3
training, including a PUE of 1.10. We divide by that PUE to obtain 1,170 MWh of IT energy before
applying the relative saving and the U.S. data-centre factors. This assumes the saving carries
over, which our CIFAR-scale experiments do not prove.

    python analysis/footprint.py [results/runs]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KWH = 3.6e6  # J per kWh
GPT3_IT_MWH = 1287.0 / 1.10  # Undo the PUE in Patterson et al.'s facility-energy estimate.

SCENARIOS = {
    #              PUE   WUE    EWIF (lo, mid, hi)              gCO2/kWh
    "laptop_PT": (1.00, 0.00, (1.476, (1.476 + 3.142) / 2, 3.142), 128),
    "dc_US_avg": (1.17, 0.55, (3.142,) * 3, 384),
    "dc_Arizona": (1.18, 1.63, (4.959,) * 3, 384),
    "dc_Ireland": (1.19, 0.02, (1.476,) * 3, None),
}


def water_l(kwh, pue, wue, ewif):
    return kwh * (wue + pue * ewif)


def project_us_footprint(savings_fraction: float) -> tuple[float, float]:
    """Return projected water and CO2e savings in m³ and metric tonnes."""
    pue, wue, ewif, carbon_intensity = SCENARIOS["dc_US_avg"]
    saved_it_kwh = GPT3_IT_MWH * 1000 * savings_fraction
    water_m3 = water_l(saved_it_kwh, pue, wue, ewif[1]) / 1000
    co2e_t = saved_it_kwh * pue * carbon_intensity / 1e6
    return water_m3, co2e_t


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for d in sorted(root.iterdir()):
        if not (d / "summary.json").exists():
            continue
        c = json.loads((d / "config.json").read_text())
        ep = [json.loads(l) for l in (d / "epochs.jsonl").read_text().splitlines()]
        e = sum(r.get("energy_j") or 0 for r in ep)
        steady = ep[1:] or ep
        rows.append({
            "name": d.name,
            "group": re.sub(r"_s\d+$", "", d.name),
            "dataset": c["dataset"], "level": c["level"], "method": c["method"],
            "drop_last": c["drop_last"], "cudnn_benchmark": c["cudnn_benchmark"], "epochs": c["epochs"],
            "energy_kwh": e / KWH,
            "train_s": sum(r["train_s"] for r in ep),
            "mhz": np.mean([r.get("sm_clock_mhz_mean", np.nan) for r in steady]),
            "util": np.mean([r.get("gpu_util_mean", np.nan) for r in steady]),
            "throttled": np.mean([r.get("frac_sw_thermal", np.nan) for r in steady]) > 0.5,
        })
    return pd.DataFrame(rows)


def baseline_group(row, groups: set[str]) -> str | None:
    dl = "_dl" if row.drop_last else ""
    nb = "_nobench" if not row.cudnn_benchmark else ""
    for cand in (f"{row.dataset}_{row.level}_full{dl}{nb}_e40", f"{row.dataset}_{row.level}_full{nb}_e40",
                 f"{row.dataset}_{row.level}_full_e40"):
        if cand in groups:
            return cand
    return None


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
    df = load_runs(root)
    g = df.groupby("group").agg(
        n=("name", "count"), energy_kwh=("energy_kwh", "mean"), train_s=("train_s", "mean"),
        mhz=("mhz", "mean"), util=("util", "mean"), throttled=("throttled", "mean"),
        dataset=("dataset", "first"), level=("level", "first"), method=("method", "first"),
        drop_last=("drop_last", "first"), cudnn_benchmark=("cudnn_benchmark", "first"),
    )
    groups = set(g.index)

    out = []
    for name, r in g.iterrows():
        base = baseline_group(r, groups)
        if base is None:
            continue
        b = g.loc[base]
        saved_kwh = b.energy_kwh - r.energy_kwh
        # A different thermal state is only an *external* confound when the GPU was busy (>85%) in
        # both runs; a mostly idle GPU (e.g. cuDNN re-autotuning) staying cool is caused by the method.
        state_differs = round(r.throttled) != round(b.throttled) and min(r.util, b.util) > 85
        mixed = 0 < r.throttled < 1 or 0 < b.throttled < 1
        row = {
            "group": name, "baseline": base,
            "energy_Wh": r.energy_kwh * 1e3,
            "energy_saved_%": 100 * saved_kwh / b.energy_kwh,
            "time_saved_%": 100 * (b.train_s - r.train_s) / b.train_s,
            "gpu_util": r.util,
            "power_state_confound": bool(state_differs or mixed),
        }
        for s, (pue, wue, ewif, ci) in SCENARIOS.items():
            row[f"{s}_water_mL"] = water_l(r.energy_kwh, pue, wue, ewif[1]) * 1e3
            row[f"{s}_water_saved_mL"] = water_l(saved_kwh, pue, wue, ewif[1]) * 1e3
            if ci is not None:
                row[f"{s}_co2_saved_g"] = saved_kwh * pue * ci
        water_m3, co2e_t = project_us_footprint(saved_kwh / b.energy_kwh)
        row["proj_GPT3scale_US_water_saved_m3"] = water_m3
        row["proj_GPT3scale_US_co2_saved_t"] = co2e_t
        out.append(row)
    res = pd.DataFrame(out).set_index("group")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    cols = ["energy_Wh", "energy_saved_%", "time_saved_%", "gpu_util", "laptop_PT_water_saved_mL",
            "laptop_PT_co2_saved_g", "dc_US_avg_water_saved_mL", "dc_Arizona_water_saved_mL",
            "proj_GPT3scale_US_water_saved_m3", "proj_GPT3scale_US_co2_saved_t", "power_state_confound"]
    res = res[~res.index.isin(res.baseline)]  # drop baseline-vs-itself rows
    print("Savings vs full-data baseline (same dataset/level/batch-shape settings), mean over seeds\n")
    print(res[cols].round(2).to_string())

    lo, hi = SCENARIOS["laptop_PT"][2][0], SCENARIOS["laptop_PT"][2][2]
    print(f"\nlaptop_PT water uses EWIF midpoint {SCENARIOS['laptop_PT'][2][1]:.2f} L/kWh "
          f"(range {lo}-{hi}); multiply laptop values by {lo / SCENARIOS['laptop_PT'][2][1]:.2f}-"
          f"{hi / SCENARIOS['laptop_PT'][2][1]:.2f} for the range.")
    print("Water intensity per kWh of GPU energy:",
          {s: round(water_l(1, p, w, e[1]), 2) for s, (p, w, e, _) in SCENARIOS.items()}, "L/kWh")
    if res.power_state_confound.any():
        print("\nWARNING: these groups (or their baseline) ran partly in a different GPU power state "
              "(laptop thermal limit on/off) while the GPU was busy; their time/energy comparison is "
              "confounded:")
        print("  " + "\n  ".join(res.index[res.power_state_confound]))
    res.to_csv(root / "footprint.csv")


if __name__ == "__main__":
    main()
