# Epoch-1 validation comparison

Saved original-input validation results. Lower position and velocity error is better. These are preliminary, unequally exposed epoch-based comparisons.

| Run | Recipe | Position RMSE (mm) | Velocity RMSE (mm/s) | Position-error SD (mm) | Velocity-error SD (mm/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| E02 | Position-only baseline | 55.35 | — | — | — |
| E04 | Occlusion augmentation | 56.84 | — | — | — |
| E05 | + velocity supervision | 57.11 | 710.03 | 69.88 | 1115.22 |
| E06 | + acceleration penalty | 55.71 | 685.98 | 67.52 | 1086.97 |
| E07 | Alternating attention, 27 frames | 55.07 | 676.51 | 67.60 | 1074.12 |
| E08 | Alternating attention, 87 frames | 52.80 | 666.22 | 65.85 | 1064.61 |

E08 versus E07: position RMSE −4.11%, velocity RMSE −1.52%, velocity-error P99 −5.65%, spike frequency −5.39%, and affected time −12.48%. Fast-motion signed speed bias worsens from −232.31 to −360.66 mm/s, indicating more speed underestimation. This is a stability/accuracy improvement with a motion-amplitude tradeoff in the recorded epoch-1 results, not proof that context alone caused it.

## Scope

- Epoch-1 original-input validation only, not selected/final checkpoints or augmented-image evaluation.
- E02 and E04 did not log epoch-level velocity/SD diagnostics; unavailable values are null, not inferred from final results.
- E08 evaluates 1,152 clips / 293,584 frames; earlier runs evaluate 1,154 / 293,753. E08 excludes two clips too short for 87 frames.
- E08 has 14,323 updates and 39,873,579 frame exposures per epoch; the 27-frame runs have 19,671 updates and 16,995,528 frame exposures. Same epoch count does not match compute or training exposure.
- Single seed per recipe; differing losses, inputs and attention across experiments. E07 is the closest architectural control.
- No additional inference or training was run for this report. E01 single-clip fitting and E03 inference filtering are not full-data training epochs.

[Exact values and source provenance](metrics.json)
