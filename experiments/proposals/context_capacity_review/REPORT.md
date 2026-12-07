# Context and depth feasibility review

Training-only local probes, 25 timed updates after five warmups per candidate. All weights discarded. No validation/test targets used and no training experiment number assigned. Video rendering ran concurrently for part of the timing, and short measurements do not establish sustained thermal performance.

| Full-attention candidate | Parameters | Seconds/update | Approx. total hours, five epochs + final comparison | With 20% margin |
| --- | ---: | ---: | ---: | ---: |
| 27 frames, 4 blocks | 799,363 | 0.275 | 9.45 | 11.33 |
| 39 frames, 4 blocks | 800,899 | 0.408 | 13.10 | 15.72 |
| 54 frames, 4 blocks | 802,819 | 0.677 | 19.26 | 23.12 |
| 81 frames, 4 blocks | 806,275 | 1.571 | 37.33 | 44.79 |
| 27 frames, 8 blocks | 1,592,451 | 0.519 | 17.52 | 21.03 |

These projections include full stride-one epochs, per-epoch validation, and final matched comparison with E06; evaluation is extrapolated from three training clips with an allowance for metric overhead. Longer context produces fewer window starts but more frame exposures per window, so five epochs do not imply equal optimization or label-exposure budgets.

At 54 frames, two training clips are too short; at 81, thirteen are too short. All supplied validation clips support 81 frames. Short clips were omitted only for these timing estimates; a future training run requires an explicit short-clip policy. No clips were removed from the actual dataset or completed experiments.

E06 training position RMSE continued down across five epochs; original-input validation RMSE was 55.71, 52.12, 51.14, 49.86, 50.42 mm. This does not establish convergence or diagnose a capacity limit. More epochs remain a viable experiment, but an extension needs an explicit learning-rate schedule: the current cosine already reached its minimum. More depth is not yet justified as the priority by these curves and exceeds the local overnight preference for the matched five-epoch recipe.

Recommendation discussed and accepted: compare S-T-S-T attention with full attention at 27 frames, holding E06's data, losses, parameter count and five epochs fixed. This can establish whether the cheaper temporal/spatial grouping preserves quality before a fresh longer-context run. It does not guarantee better occlusion recovery. See the alternating-attention plan and its separate prelaunch benchmark.

[Measurements](timings.json) · [Timing code](benchmark.py)
