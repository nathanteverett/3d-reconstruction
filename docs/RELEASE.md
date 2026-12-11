# Motion Study 0.1.0 — local release

E11 epoch 5 is the current local demo model, selected from the December 8 blinded validation comparison. E13 is a separate research run under a free-credit-only budget; it does not change the distributed model.

## Ready

The matched frozen E07/E08 test comparison is also complete; full spread, tail and continuity metrics are in [model notes](MODEL.md#matched-e07e08-test-comparison-december-7-2026). Those are historical E08 results; E11 has no test result yet.

Final frozen E08 test evaluation is complete: 48.49 mm position coordinate RMSE on 1,142 eligible test clips. Coverage and metric definitions are in [model notes](MODEL.md#final-test-evaluation-december-7-2026); these scores must not be attributed to E11.

- Optimized Apple-silicon macOS app, E11 inference weights and install script.
- Default model selected automatically; normal inputs are a video and an agent connection.
- Optional 2D overlay smoothing; model output and exported measurements remain unchanged.
- Local engine, portable motion export and four MCP tools for inspecting clips and showing timestamps.
- Allowlisted demo ZIP and code-only source archive, each with a content manifest and checksum.
- Research history retained separately; personal footage, training data, local settings and caches excluded from the packages.

Validation of the E11 packaging update is recorded beside the archives in the local `dist` folder. The checkpoint export preserves all inference tensors exactly; setup migrates the former E08 default while keeping custom adapters available.

## Final hands-on checks

- [ ] Run the better movement video and try the intended agent client: play/scrub both views, compare raw/smoothed overlay, ask a measurable question and use its timestamp in the viewer.
- [ ] Verify a first installation on another Apple-silicon Mac. Python 3.12+ and an internet connection for uncached dependencies/models are required. The installer does not install Python itself.
- [ ] Review the social-demo footage and caption before sharing.
- [ ] Publish the intended GitHub release. The current package is a local demo, not a signed/notarized public installer; public app/checkpoint release remains a separate step.

## Deliverables

- `Motion-Study-0.1.0-macos-arm64-local-demo.zip`: app, engine and verified compact E11 weights.
- `motion-study-0.1.0-source.tar.gz`: source and runtime tests, without model weights or research data.
- Each archive has a `.sha256` sidecar and an internal file manifest.

See [installation and distribution](DISTRIBUTION.md), [model identity and results](MODEL.md), [research notes](RESEARCH.md), and [third-party notices](../THIRD_PARTY_NOTICES.md).
