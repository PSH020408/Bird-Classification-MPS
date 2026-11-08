# Results and improvements

**PARK, SEHO**

## Historical course result

| Recorded experiment | Public Macro F1 | Source |
| --- | --- | --- |
| Equal ensemble | 0.9052 | Project report |
| A:B = 0.55:0.45 | 0.9032 | Project report |
| Conditional ensemble | 0.9065 | Project report |
| Conditional ensemble + final TTA | **0.9079** | Project report and saved leaderboard |

The saved leaderboard displays fifth place among 18 entries. Intermediate rows
are the retained report's experiment history; individual intermediate artifacts
were not all saved. Internal best holdout F1 values, 0.9195 for A and 0.9003 for B,
belong to a different split. The available archive contains no final private-test
score or award record.

## Complete inference replay

The new Mac MPS run processed every public-validation image with both original
weight files and legacy TTA. All **1,400 predictions agree** with the archived
submission, and the generated CSV has the same SHA-256:

```text
2cbeefa417e25e86694ec5189c534db920ba44e24176db006cc392cbd53098b6
```

The loop took 98.0803 seconds, approximately 14.274 images/s, with batch size 4,
TTA chunk size 8 and workers 0. Model B was used on 161 images. The timer includes
image reading, transforms and prediction, and excludes model initialization and
artifact downloading. This is a single observed M4 Pro run, not a general
throughput guarantee.

The replay establishes reproducibility of the stored class predictions. Macro F1
is still the historical server-scored result because public-validation
ground-truth labels are not available locally.

## What was learned

Combining different backbones is a design choice to evaluate, not an automatic
improvement. The reported weighted ensemble scored below the equal ensemble.
Conditional combination provided a way to retain A's confident decisions while
adding B for uncertain cases. A confidence threshold is not a calibrated
correctness probability.

The TTA review also distinguishes code geometry from an intuitive explanation.
Changing resampling settings can change predictions even when crop coverage
barely changes. A matched experiment is needed to attribute a gain to a mechanism.

## Next useful improvements

| Area | Current limitation | Bounded next experiment |
| --- | --- | --- |
| Selection | Public feedback was used while tuning | Freeze an independent internal holdout and retain per-image probabilities |
| Ensemble | Complete intermediate ablation artifacts are absent | Compare A-only, B-only, equal and gated predictions under identical transforms |
| Confidence | Threshold is heuristic | Measure calibration and choose the gate on the locked holdout |
| TTA | Historical scales mainly vary resampling | Compare legacy and true zoom coverage with unchanged weights/labels |
| Local compute | One replay timing, no baseline speedup study | Measure gate rate, latency and peak memory against always-B inference |
| Training | Maintained batch/schedule differ from submitted code | Run a documented full-budget campaign and save complete state |

Localization, part crops, larger backbones or distillation are proposals. They
need comparable experiments before any numerical gain can be stated. The
provider's CUB/ImageNet overlap notice also limits global benchmark comparisons.
