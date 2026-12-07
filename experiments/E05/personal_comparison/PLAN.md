# E05 follow-up — IMG_6066 comparison with E02

Authorized 2026-12-04: make the video after comparing E05 with E02. This is a frozen-checkpoint demonstration within E05, not a new training experiment.

- Compare E02 epoch 5 with E05's validation-selected epoch 3. Verify completed training, checkpoint/source hashes, original video and existing detector cache.
- Use the identical original 898-frame 2D coordinate/confidence stream for both models. Retain all overlapping 27-frame windows, their uniform averaging and original timestamps. No new detector inference, filtering, interpolation, confidence changes or hidden joints.
- Recompute E02 and verify agreement with its saved personal-video reconstruction. Preserve all earlier E02/E04 media and executed experiment files.
- Render the complete source video with shared 2D detections, E02 and E05 skeletons side by side on matched fixed axes and views. Show 2D/3D displacement plots labeled as motion, not accuracy. Export an additional half-speed ending from 24 seconds onward; retain every frame.
- Reuse the previously selected events 744→745, 756→757 and 895→896. Save their motion-diagnostic table and full-precision values. There is no reference 3D for this personal recording, so reduced displacement does not establish accuracy or preservation of all genuine motion.
- Keep footage, pose arrays and rendered media local. W&B receives the plan/source, hashes, aggregate diagnostics/table and model-artifact references only.
- Fully decode both exports to verify frame count and FPS; inspect encoded frames for layout, legibility and model labels. Record the completed follow-up in the roadmap after verification.
