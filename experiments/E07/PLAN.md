# Alternating attention — authorized preparation

The user selected alternating attention at 27 frames on 2026-12-04 after discussing the E06 review and measured context/depth cost. Assign E07 only when launching. The personal-video comparison is a separate local E06 follow-up.

## Question and sole experimental change

Can alternating spatial and temporal attention preserve E06's reconstruction and motion quality while reducing training cost? Replace four full joint-time attention blocks with **S → T → S → T**. Each block still contains exactly one pre-normalized attention sublayer and one pre-normalized feedforward sublayer, each with residual connections.

Spatial attention processes 13 joints independently within each frame (`B*T` sequences of length `J`). Temporal attention processes 27 frames independently for each joint (`B*J` sequences of length `T`). Temporal attention remains bidirectional. Learned joint/time embeddings, input projection and shared XYZ regression remain unchanged. This is four attention operations total, not four spatial-plus-temporal pairs.

Reuse the project's independently implemented Block/Attention components. Match all 799,363 parameters and fresh seeded initial values to E06; tensor grouping is the change. Because state-dictionary shapes match, checkpoint consumers must honor `attention=factorized_alternating` and construct `AlternatingReconstructor`; loading these weights into the full-attention forward path would be incorrect.

## Matched controls

Fresh seed 42, width 128, heads 4, FFN expansion 4, context 27, joints 13, batch 32, float32, dropout 0. Original supplied splits and cached E04 image-occlusion inputs unchanged. Full stride-one shuffled epochs without replacement; five epochs / 98,355 updates. Same AdamW, learning rate 0.001, 1,000-update linear warmup, cosine to 0.00001, weight decay 0.01, clip norm 1.

Keep position MSE, supervised velocity MSE weight **0.0009750743632734987 s²**, and predicted-acceleration penalty weight **1.4434508669045603e-7 s⁴**. Copy E06's training-only calibration record and thresholds unchanged; do not recalibrate for the new architecture. E06's selected epoch-4 checkpoint is the full-attention control.

## Evaluation and interpretation

Original-input validation after every epoch; unique frames after uniform overlap stitching at native FPS. Retain all epoch checkpoints and choose the lowest position RMSE for the same selection rule as E06. Final six-condition comparison: E06 versus alternating, each on original, matched-clean and occluded validation inputs. Verify E06's original 49.86010288472391 mm score and complete 1,154-clip / 293,753-frame coverage. No test evaluation.

Retain position/velocity/acceleration/jerk errors, SD and tails; raw acceleration/jerk magnitudes; fixed velocity-error spike counts, rates and durations; fast-motion speed bias and peak timing/amplitude; coverage and region/action/joint breakdowns. Lower raw motion alone is not success. Report training speed, sampled memory and parameter count alongside accuracy. This tests one small architecture, not a universal ranking or a guarantee of fewer personal-video jumps.

If quality remains competitive and measured cost drops substantially, propose a fresh longer-context model next. Do not increase context or depth in this run. A future longer-context comparison must resolve short clips, changed stride-one window counts/frame exposure and differing physical context at native 60/120 FPS versus the personal video's ~30 FPS.

## Checks and operation

Test parameter/initialization equality, spatial isolation, temporal isolation with future-frame influence, batched reshape equivalence and gradients. Verify evaluator equivalence and exact checkpoint/optimizer continuation on training clips. Benchmark 100 updates plus training-clip evaluation on this Mac; include the slower full-attention baseline in the final comparison estimate, plus 20% margin. Discard check/benchmark weights. Launch only within the 12-hour local preference. Use caffeinate, periodic atomic checkpoints and W&B plan/source/config/data artifacts and result tables. No personal-video data or derived personal-video diagnostics are uploaded in this training run.
