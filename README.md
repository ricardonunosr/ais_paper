# Does Saving Samples Save Time?

Real compute savings of dynamic data pruning (InfoBatch) under different training-pipeline
optimization levels. Individual assignment for *Artificial Intelligence and Society*
(M.IA, U.Porto, 2026/2027). See [PLAN.md](PLAN.md) for research questions and timeline.

## Setup

Requires an NVIDIA GPU and Python 3.10+. Tested on an RTX PRO 1000 Blackwell Laptop GPU
(8 GB) under WSL2, PyTorch 2.11 + CUDA 12.8.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e .
```

CIFAR-10 is downloaded automatically to `data/` on the first run.

## Usage

Single run (any config key can be overridden as `key=value`, see `src/ibstudy/config.py`):

```bash
.venv/bin/python -m ibstudy.train level=L3 method=infobatch prune_ratio=0.5 epochs=40 seed=0
```

Experiment grids (resumable, randomized order):

```bash
.venv/bin/python scripts/run_grid.py tierA --list   # status
.venv/bin/python scripts/run_grid.py tierA          # CIFAR-10: RQ1 + RQ2
.venv/bin/python scripts/run_grid.py tierB          # CIFAR-10-LT: RQ3 + RQ4
```

Speed benchmark of all pipeline levels:

```bash
.venv/bin/python scripts/bench.py --epochs 5 --preheat 60
```

Analysis:

```bash
.venv/bin/python analysis/summarize.py     # all configs: time, energy, accuracy (mean over seeds)
.venv/bin/python analysis/rq3_classes.py   # CIFAR-10-LT per-class accuracy and prune rates
.venv/bin/python analysis/footprint.py     # water and CO2 footprint and savings (Li et al. 2023)
.venv/bin/python analysis/figures.py       # report figures -> figures/*.pdf, *.png
```

The footprint uses `water = E * (WUE + PUE * EWIF)` and `CO2 = E * PUE * carbon intensity`, with
data-centre PUE/WUE/EWIF from Li et al. (arXiv:2304.03271, Table 1) and grid carbon intensity from
Ember (2025). Energy is GPU-only, so absolute values are lower bounds; see the script docstring.

Or everything at once: `./reproduce.sh`.

## Pipeline levels

| Level | Data | Precision | Host syncs | Compile |
|---|---|---|---|---|
| L0 | CPU `DataLoader` + torchvision transforms | fp32 | `.item()` every step | no |
| L1 | CPU `DataLoader` | bf16 autocast + channels_last | none per step | no |
| L2 | dataset resident on GPU, GPU crop/flip | bf16 + channels_last | none | no |
| L3 | as L2 | bf16 + channels_last | none | `torch.compile` |

## Methods

- `full`: standard training on all samples
- `infobatch`: InfoBatch (Qin et al., ICLR 2024), ported from the
  [official implementation](https://github.com/NUS-HPC-AI-Lab/InfoBatch).
  `ib_impl=official` keeps scores on the CPU with a host sync every step, as upstream;
  `ib_impl=gpu` keeps them on the GPU (same algorithm, no per-step sync)
- `random`: random dynamic pruning, budget-matched to InfoBatch
- `full` with fewer epochs: budget-matched baseline
- `classaware`: class-aware InfoBatch (per-class "well-learned" threshold)

## Outputs

Each run writes to `results/runs/<name>/`:

- `config.json`: full resolved configuration
- `epochs.jsonl`: per epoch: samples, steps, train/plan/eval/data-wait time, GPU energy (J),
  power, SM clock, temperature, clock-limit reasons, test accuracy, per-class accuracy
- `summary.json`: totals, steady-state epoch time, warm-up overhead, environment
- `samples.npz`: per-sample labels, prune counts, final loss, InfoBatch scores

## Measurement notes

- Laptop GPUs are thermally limited: on the test machine the SM clock drops from ~2350 to
  ~1780 MHz after about 2 epochs (`sw_thermal`), making epochs ~24% slower, and the sustained
  state differed between sessions. The final results therefore use a **locked GPU clock**
  (`nvidia-smi --lock-gpu-clocks=1800,1800` from an admin Windows shell; reset with
  `nvidia-smi --reset-gpu-clocks`), which gives ~0.3% epoch-time variation. Runs also pre-heat
  the GPU (`preheat_s`), grids run in randomized order, and clocks plus limit reasons are logged.
- Epoch 0 includes cuDNN autotuning and `torch.compile`; it is reported separately.
- With `cudnn.benchmark=True`, every new batch shape costs ~4 s of autotuning on the test GPU.
  Dynamic pruning changes the epoch size, hence the tail-batch shape, every epoch; use
  `drop_last=true` (or `cudnn_benchmark=false`) for shape-stable batches.
- The NVML total-energy counter is unreliable under WSL2; energy is integrated from sampled power.
- Keep code and data on the Linux filesystem under WSL (not `/mnt/c`).

## Repository layout

```
src/ibstudy/   config, data pipelines, model, pruning methods, LR schedule, GPU monitor, train
scripts/       bench.py, run_grid.py
analysis/      notebooks/scripts producing the report figures
results/       run outputs (git-ignored)
```

## References (code and data)

- InfoBatch: https://github.com/NUS-HPC-AI-Lab/InfoBatch (Qin et al., ICLR 2024)
- CIFAR-10/100: Krizhevsky, 2009
- ResNet-18 CIFAR variant: https://github.com/kuangliu/pytorch-cifar
