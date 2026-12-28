# Results (final, GPU clock locked at 1800 MHz)

Runs: 35 (tier A, CIFAR-10) + 25 (tier B, CIFAR-10-LT), 0 failures, Dec 27-28 2026.
Clock across all runs: 1785-1787 MHz. ResNet-18, 40 epochs, batch 128, one-cycle LR.
Regenerate: `analysis/summarize.py`, `analysis/rq3_classes.py`, `analysis/footprint.py`.

## RQ1: how much of the theoretical saving is real?

InfoBatch r=0.5 trains on 64.3% of samples: theoretical saving 35.7%.
Efficiency = real time saving / theoretical saving.

| Level | Official impl. (default) | Sync-free impl. (default) | Sync-free + fixed batch shape |
|---|---|---|---|
| L0 naive | 22.0% (0.61) | 23.6% (0.66) | 36.0% (1.01) |
| L1 +AMP | 6.0% (0.17) | 12.8% (0.36) | 35.9% (1.00) |
| L2 +GPU data | 6.2% (0.17) | 11.6% (0.32) | 36.0% (1.01) |
| L3 +compile | **-5.5% (slower than full data)** | 8.8% (0.25) | 35.5% (0.99) |

- Cause: with `cudnn.benchmark=True`, each pruned epoch has a new tail-batch size, which costs
  ~4 s of cuDNN autotuning. Fixed per epoch, so it matters more as the pipeline gets faster.
- `cudnn.benchmark=False` also recovers most of it: 32.7% (0.92) at L3.
- The official per-step `.cpu()` sync adds a further 5-14 points of lost saving at L1-L3.
- Energy vs time: with default settings, energy saving (28-32%) is much larger than time saving
  (9-24%), because the GPU idles at low power while cuDNN autotunes. Time and energy diverge.

| L3 configuration | Time (s) | GPU util. | Energy saved | Time saved |
|---|---|---|---|---|
| Full data | 406 | ~97% | - | - |
| InfoBatch, default | 371 | 74% | 27.7% | 8.8% |
| InfoBatch, official, default | 428 | 65% | 24.9% | -5.5% |
| InfoBatch, fixed shape | 255 | 97% | 36.2% | 35.5% |

## RQ2: accuracy vs cost (CIFAR-10, L3, fixed batch shape, 3 seeds)

| Method | Samples | Time (s) | Energy (kJ) | Test acc. (%) | Worst class (%) |
|---|---|---|---|---|---|
| Full data, 40 ep | 100% | 396 | 15.5 | 94.10 ± 0.19 | 87.6 |
| InfoBatch r=0.3 | 79% | 313 | 12.1 | 94.03 ± 0.26 | 86.6 |
| InfoBatch r=0.5 | 64% | 255 | 9.9 | 93.68 ± 0.13 | 85.9 |
| Full data, 26 ep (matched budget) | 64% | 259 | 10.1 | 93.69 ± 0.19 | 86.7 |
| Random pruning (matched budget) | 64% | 256 | 9.9 | 93.63 ± 0.22 | 86.0 |
| InfoBatch r=0.7 | 50% | 200 | 7.7 | 93.23 ± 0.16 | 85.6 |

- r=0.3 is close to lossless (-0.07 pt) for 21% less time.
- At r=0.5, InfoBatch = training fewer epochs = random pruning (all within noise) on balanced
  CIFAR-10 at 40 epochs.

## RQ3/RQ4: who pays? (CIFAR-10-LT, imbalance 100, 5 seeds)

| Method | Overall | Frequent c0-2 | Medium c3-6 | Rare c7-9 | Worst class |
|---|---|---|---|---|---|
| Full data | 71.74 ± 0.74 | 93.95 | 73.89 | 46.68 ± 1.50 | 39.8 |
| InfoBatch r=0.5 | 71.21 ± 0.51 | 93.08 | 72.37 | **47.79 ± 1.05** | 39.3 |
| Class-aware InfoBatch | 70.82 ± 0.64 | 93.14 | 72.06 | 46.86 ± 1.01 | 38.7 |
| Random (matched) | 70.44 ± 0.56 | 93.31 | 72.14 | 45.31 ± 0.60 | 36.8 |
| Fewer epochs (matched) | 70.20 ± 0.71 | 92.78 | 71.96 | 45.29 ± 1.48 | 37.4 |

Prune rate per class (% of pruning epochs skipped), c0 = 5000 images ... c9 = 50 images:

| Method | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9 |
|---|---|---|---|---|---|---|---|---|---|---|
| InfoBatch | 44.8 | 45.8 | 33.3 | 25.2 | 24.2 | 13.1 | 13.6 | 11.9 | 6.0 | 3.8 |
| Class-aware | 41.0 | 42.4 | 36.3 | 33.8 | 33.7 | 31.2 | 30.6 | 30.2 | 28.4 | 29.2 |
| Random | 38.8 | 38.9 | 38.9 | 38.9 | 39.0 | 39.2 | 39.0 | 38.8 | 38.7 | 38.2 |

- Unlike balanced CIFAR-10, on long-tailed data InfoBatch beats both matched baselines
  (+0.8-1.0 overall, +2.5 on rare classes): its loss threshold implicitly rebalances classes.
- The medium classes pay (-1.5 pt vs full data).
- Class-aware InfoBatch (our variant) removes the implicit rebalancing and is worse than
  InfoBatch: the hypothesis was refuted.

## Footprint (analysis/footprint.py, Li et al. 2023 method)

Water per kWh of GPU energy: laptop PT ~2.3 L (range 1.5-3.1), US data centre 4.2, Arizona 7.5,
Ireland 1.8. Per run the savings are millilitres (InfoBatch r=0.5 fixed shape, L3: ~3.6 mL water,
0.2 g CO2 on the PT grid).

Hypothetical projection to a GPT-3-scale run (1287 MWh, US-average data centre), assuming the
relative saving carries over:

| L3 configuration | Energy saved | Water saved | CO2 saved |
|---|---|---|---|
| InfoBatch r=0.5, fixed shape | 36% | ~1970 m3 | ~209 t |
| InfoBatch r=0.5, default | 28% | ~1510 m3 | ~160 t |
| InfoBatch r=0.5, official, default | 25% | ~1350 m3 | ~144 t |
| InfoBatch r=0.7, fixed shape | 50% | ~2740 m3 | ~292 t |

Note: the time cost of the default configurations is much larger than their energy cost
(L3 official: 25% less energy but 5% *more* time).
