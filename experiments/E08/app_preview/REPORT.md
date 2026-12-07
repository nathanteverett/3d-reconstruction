# E08 local Motion Study preview

Opened **IMG_6066 · E08 · 87 frames** in the native Motion Study app on December 6, 2026. This uses run `5d16a15b`'s selected epoch-5 checkpoint and its actual alternating S→T→S→T architecture. The adapter loads the existing checkpoint in place and verifies the checkpoint and architecture-source hashes.

Reused all 898 cached original 2D detections and the existing H.264 playback copy. All reconstructed positions are finite. Complete 87-frame windows are averaged over their overlaps, with no additional smoothing. The motion-file coordinate conversion was verified by roundtrip (maximum rounding error below 0.051 mm).

Source footage, 2D overlay and E08 3D motion were visibly verified together during playback. Restarting the app resolved an initially blank video pane without any app-source changes. Left the clip paused at the beginning. E08 is now the configured local reconstruction adapter; previous settings are saved in `app_settings_before.json`. Earlier library clips remain available under **All clips**.

This is a qualitative personal-video preview: IMG_6066 has no reference 3D, so it provides no accuracy measurement. No detector rerun, checkpoint copy, training, test-split evaluation or upload was performed.

[Provenance and library location](manifest.json) · [Adapter](e08_adapter.py) · [Preparation helper](prepare.py)

## V1 app preparation, December 6

The active app adapter is now packaged as `motion_tool.e08:create`; it accepts the exact verified E08 checkpoint at an external path and uses an exact copy of the frozen architecture. The desktop settings point directly to the existing checkpoint, with the old experiment-helper import path cleared. Exact packaged-versus-training-model parity and missing-detection coverage passed.

Added a default-on **Smooth overlay** checkbox for display only: a centered median (±0.067 s) followed by a Gaussian (sigma 0.06 s, ±0.15 s support). This uses future frames, leaves missing detections missing and never writes back to the source motion data. The 3D viewer, exports, model inputs and agent measurements are unchanged. The native app was rebuilt and its raw/smoothed toggle and playback were checked.

On the existing 898-frame clip, 2D per-frame displacement P99 changes from **53.95 to 32.35 px**; second-difference magnitude P99 changes from **127.35 to 9.88 px**. These quantify display smoothing, not accuracy; real fast movement can also be attenuated. [Display-only check](overlay_display_check.json).

The local MCP stdio connection successfully exercised `list_motions`, `describe_motion`, `get_positions` and `show_moment`, including moving the open app to the beginning. No external agent provider was used by this check. [Connection check](agent_connection_check.json). The user's next-video and chosen-agent acceptance test remain pending.
