# E03 — Error spread and outliers

Post-hoc analysis of the same six selected validation clips. No new model inference, tuning, or dataset expansion.

These statistics describe **3D joint error magnitudes**, not variation in the athlete's actual motion. SD uses `ddof=0`; P99 is the 99th percentile. Frames are correlated, and this selected sample does not support a significance or generalization claim.

| Condition | Position SD (mm) | Position P99 (mm) | Velocity SD (mm/s) | Velocity P99 (mm/s) |
| --- | ---: | ---: | ---: | ---: |
| Control | 75.22 | 400.84 | 1128.59 | 5737.24 |
| Kalman | 79.75 | 422.80 | 1122.90 | 5290.71 |
| Gate | 75.00 | 393.15 | 1098.18 | 5468.94 |
| Both | 76.67 | 402.69 | 1070.15 | 5141.09 |

- **Position:** gate-only slightly tightened spread (−0.3% SD, −1.9% P99). The other conditions increased SD. On the *same baseline worst 1%* of joint observations, gate-only reduced mean error 543.52→509.94 mm (−6.2%); improvements at selected extremes did not translate into lower overall position RMSE.
- **Velocity:** both reduced SD 5.2% and P99 10.4%, but mean error increased 906.88→922.48 mm/s and P95 increased 2685.42→2836.11 mm/s. Tail improvement coexists with regression elsewhere. Maximum error did not improve for both or Kalman-only.
- Personal footage lacks 3D labels. Its predicted-speed statistics are included only as motion diagnostics, never error or accuracy.

SD is sensitive to extreme values; the machine-readable output also includes median, unscaled MAD, IQR, per-case/per-joint summaries and a paired baseline-tail analysis. [NIST explanation](https://www.itl.nist.gov/div898/handbook/eda/section3/eda356.htm). [Exact statistics](results/tail_analysis.json) · [tail plot](results/error_tails.png).

**Proposed next step:** evaluate the unchanged four conditions across full validation first, reporting overall, per-movement and per-joint position/velocity errors and tails. The selected pilot cannot establish their typical prevalence. Full training-set evaluation is secondary: it measures behavior on motions used to fit the reconstructor, not held-out performance. Cached-window timing projects about 36 minutes for four validation conditions and 86 additional minutes for training, before added filtering/reporting and hardware variability. No broader evaluation has been launched; keep the completed test set untouched.
