# Cloud extraction cost comparison

Prices checked 2026-11-30 for the authorized full AthletePose3D experiment. Status updated 2026-12-01: **The initial stage stopped early after 377 clips; extraction has resumed through the deployed automatic continuation job.** Reconstruction training has not started. Published rates below remain separate from measured job costs. See the [current execution and preparation record](PLAN.md), including the bounded continuation and completed smoke check.

Measured follow-up: concurrent calls to the same CPU preprocessors reached 18.5–21 FPS on L4, with bitwise-identical model inputs verified on each benchmark warmup batch. This projects $18.9–21.3 for inference alone; complete-clip timing adds downloads and decoding and projects roughly $27–37. These are sample-based estimates, not a guarantee that the $30 monthly credit covers the whole release. The first full-data tranche uses four L4 workers capped at four hours each, approximately $17.85 configured compute before startup. [Live W&B extraction](https://forge.coreweave.com/wandb/nathanteverett/3d-reconstruction/runs/2kyliu31). The L40S comparison was cancelled while waiting for capacity; no comparative throughput was measured.

| Option | Verified price | Interpretation |
| --- | --- | --- |
| Modal Starter | $30/month included compute; L4 GPU $0.7992/hour before CPU/RAM | Potentially $0 out of pocket if unused credits cover the job. Not the lowest paid hourly price. |
| Vast.ai RTX 3060, offer `62431832` | $0.10756/hour including 80 GB disk; inbound $0.002604/GB | Low-cost verified on-demand candidate, 12 GB GPU RAM, Japan. Benchmark throughput and recheck availability before renting. |
| Vast.ai RTX 3060 laptop, offer `59230947` | $0.10030/hour including 80 GB disk; inbound $0.01333/GB | Lowest hourly result in the filtered snapshot, but higher transfer cost and unknown sustained throughput. |
| Vast.ai RTX 3090, example offer `30580303` | $0.24296/hour including 80 GB disk; inbound $0.01302/GB | Faster-GPU candidate, not yet benchmarked for this workload. |
| Runpod RTX A5000 | Published $0.27/hour plus storage | Alternative published rate; no available instance reserved or benchmarked. |

[Modal pricing](https://modal.com/pricing) · [Vast pricing components](https://docs.vast.ai/guides/instances/pricing) · [Vast live offer API](https://docs.vast.ai/api-reference/search/search-offers) · [Runpod pricing](https://www.runpod.io/pricing)

Vast offers were queried from the public search endpoint with one GPU, at least 12 GB GPU RAM, 16 GB host RAM, four CPU cores, 80 GB disk, advertised download bandwidth at least 100 Mbps, host verification, and reliability at least 0.99. These filters identify candidates; they do not establish runtime or certify host behavior. The larger RTX 3090 query used a 0.98 reliability floor. See the saved [offer snapshot](results/cloud_offers.json) for exact fields. Rates and availability may change.

## Cost examples, not runtime forecasts

- The desktop RTX 3060 candidate would cost about **$2.68 for 24 running hours plus the 37.53 GB archive download**, before small additional model/output transfers and any retained storage. This does not assert it needs 24 hours.
- Modal L4 plus four physical CPU cores and 16 GiB memory at the published Function rates is **$1.115712/hour** at those CPU/RAM levels. If a benchmark measured 20 frames/second, 1,277,221 frames would take 17.74 GPU hours, or about **$19.79 before other setup/compute charges**. That is a hypothetical throughput scenario, not measured CUDA performance. Resource use can affect billing.
- Modal credits could cover that scenario; exceeding credits creates charges unless a spend limit prevents them. Modal requires a payment method even when using credits. A $30 usage budget and $0 net spend limit are proposed for an initial credit-only attempt, subject to available credits and dashboard settings. [Billing requirements](https://modal.com/docs/guide/billing), [budget and spend-limit semantics](https://modal.com/docs/guide/budgets).

**Recommendation:** distinguish the lowest paid rate (Vast candidates) from potentially zero initial out-of-pocket cost (Modal credits). Benchmark a representative sample before deciding which completes the job most cheaply. The user has now created and connected a Modal account; actual GPU throughput is the next dependency. The approximately $100 project budget remains a ceiling, not a target spend.

## Recurring experiments and cache reuse

The expensive frozen 2D extraction is performed once per dataset/frontend/crop revision. Preserve its frame-level coordinates and confidence with source/model hashes. Full attention, alternating/staged attention, 27/81-frame contexts, and position/velocity-loss experiments can reuse that cache. Changing the 3D attention mechanism does not reduce or repeat the estimated 103-hour local extraction cost. A changed 2D model or crop pipeline would require a new cache.

For the existing 27-frame full-attention reconstructor, extrapolating the E01 batch-4 benchmark to one pass through all 629,464 training windows gives **1.56 Mac hours**, before data overhead and evaluation. This is a throughput projection, not a full-set training measurement or a convergence budget. Factorized/staged runtime remains unmeasured; reduced attention work does not translate directly into the same reduction in total runtime. Local runs have no cloud rental charge; electricity consumption has not been measured.

Modal's Starter allowance is **$30 of compute per month**, not a one-time introductory credit. At the published Function rates with four physical CPU cores and 16 GiB RAM per active GPU container:

| GPU | GPU + CPU/RAM per hour | Single-GPU hours covered by $30 |
| --- | ---: | ---: |
| T4 | $0.906912 | 33.1 |
| L4 | $1.115712 | 26.9 |
| A10 | $1.418112 | 21.2 |
| L40S | $2.267712 | 13.2 |

These are allowance conversions, not equal-work comparisons. Actual resource usage, setup, and other compute consume credits too. Parallel GPU containers consume the allowance simultaneously; 27 single-GPU hours do not mean 27 wall-clock hours on multiple GPUs. [Published rates and recurring allowance](https://modal.com/pricing).

In the hypothetical 20-FPS L4 extraction scenario above, extraction uses 17.74 hours/$19.79 and leaves approximately $10.21, or 9.15 L4 hours at the same resource levels, from that month's unused $30 allowance before other charges. If extraction instead achieves 50 FPS, it uses approximately 7.10 hours/$7.92. Neither CUDA rate is measured. A meaningful number of subsequent experiments requires measuring each 3D workload and declaring its training budget; do not infer cloud speed from the Mac or promise a number of free runs.

The preferred division remains: cloud extraction once, cache locally, then benchmark/train each 3D experiment on the Mac first. Cloud training remains available for cases where measured local runtime or memory warrants it.
