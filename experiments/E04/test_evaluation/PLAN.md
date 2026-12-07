# E04 — authorized held-out test evaluation

User authorization: “do e4 on the test split.” This is an evaluation follow-up within E04, not a new training experiment.

Freeze the E04 epoch-5 checkpoint already selected by original-input validation. Evaluate all 1,144 supplied test clips / 279,748 frames using original cached detector inputs, the existing 27-frame model, evaluation batch 32 and uniform averaging of every stride-one window. Keep target validity, camera/root coordinates and units unchanged. No synthetic occlusions, input repair, filtering, smoothing or weight updates.

Report coordinate RMSE, mean joint-distance error, error SD/P95/P99, native-time adjacent-frame velocity errors, and movement/joint/recording breakdowns. Compare position metrics with E02's previously recorded one-time test results; do not rerun E02 or substitute validation velocity/tail metrics for missing test counterparts.

Use the Mac GPU. Existing timing projects roughly 9–12 minutes including cache checks and reporting. Save each clip's result with input/output hashes so an interruption resumes the same frozen evaluation. Once completed, refuse additional inference and return the recorded result. Version the plan, source identities and aggregate results in W&B; retain clip arrays locally. Checkpoint selection and configuration do not change in response to test outcomes. Supplied-split independence limitations remain.
