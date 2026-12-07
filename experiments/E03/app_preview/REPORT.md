# E03 local Motion Study review

Imported the cached combined Kalman + gate result as a separate local clip, **IMG_6066 · E03 Kalman + gate**. The 2D filter precedes the frozen E02 reconstructor; this is not final-3D smoothing. Original clip/checkpoint/source video are preserved. The native app displays the reconstruction and overlay and advances playback. No detector or model rerun, and no new experiment number.

The user reports worse jumping. A posthoc check found **7 of 8 forced resets increased both the same-joint 2D step and reconstructed 3D step relative to control**. At 23.637 s, the reconstructed step is **16.54 mm control → 611.50 mm combined**; at 24.437 s, **28.72 → 552.81 mm**. The implementation extrapolates rejected observations for up to 0.20 s, then resets directly to the current detection. These event alignments support reset-driven discontinuities; they do not establish that every visible jump has this cause. Original scores also remain attached to substituted coordinates, and the reconstructor was not trained on these filtered inputs.

This supports retaining E03 as a negative result, not adopting this configuration for the app. Offline output refinement remains a separate proposal. No reference 3D exists for IMG_6066; step magnitudes are not accuracy measurements.

[Reset details](reset_diagnostic.json) · [Import helper](prepare.py)

Playback verification: rebuilt the existing local app and reopened the separate E03 clip. Source footage, filtered 2D overlay and 3D reconstruction are now visibly rendered together, including playback around 24 s; left paused there. A fully decoded, silent H.264 compatibility copy preserves all 898 frames and original dimensions. Original MOV and original E02 library entry remain untouched. No app source changes. [Playback manifest](../cache/app_preview/playback_proxy.json).
