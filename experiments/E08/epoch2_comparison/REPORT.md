# Epoch-2 validation comparison

Saved original-input results. Lower error is better.

| Run | Recipe | Position RMSE (mm) | Velocity RMSE (mm/s) | Position-error SD (mm) | Velocity-error SD (mm/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| E02 | Position-only baseline | 52.47 | — | — | — |
| E04 | Occlusion augmentation | 52.88 | — | — | — |
| E05 | + velocity supervision | 53.29 | 679.69 | 67.44 | 1083.32 |
| E06 | + acceleration penalty | 52.12 | 665.12 | 66.93 | 1066.45 |
| E07 | Alternating attention, 27 frames | 48.63 | 651.56 | 60.94 | 1046.25 |
| E08 | Alternating attention, 87 frames | 49.45 | 652.99 | 60.72 | 1051.39 |

E08 is second-lowest on recorded position RMSE and available velocity RMSE, behind E07. Relative to E07: position +1.69%, velocity +0.22%, position-error SD −0.35%, velocity-error SD +0.49%, velocity-error P99 −1.80%, spike frequency +2.61%, affected time −4.88%. Fast-motion signed speed bias is −280.79 versus −265.72 mm/s (more underestimation). Continuity findings are mixed; longer context has no clear overall advantage after two epochs.

## Scope

- Original-input epoch-2 validation; not augmented-image evaluation or selected final checkpoints.
- E02/E04 did not log these epoch-level velocity/SD metrics; missing values remain null.
- E08: 1,152 validation clips / 293,584 frames. Others: 1,154 / 293,753. Two short clips are excluded for 87-frame eligibility.
- E08 has 28,646 updates after two epochs versus 39,342 for the 27-frame runs, but more frame exposures and different overlap averaging. Epoch counts do not match compute or exposure.
- One seed per recipe. No additional inference or changes to the running training job. E01 single-clip fitting and E03 filtering have no comparable full-data epochs.

[Exact metrics and source provenance](metrics.json)
