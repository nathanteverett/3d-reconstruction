# Third-party notices

This repository's own code is licensed under Apache-2.0 ([LICENSE](LICENSE)). Code-only source archives exclude model weights, datasets and footage. The local macOS demo includes this project's compact E11 inference checkpoint; it does not include dataset files or personal footage, and has not been published as a public weight release. The third-party components below are downloaded or installed separately, under their own terms.

## Models downloaded at first run

Downloaded from Hugging Face at the revisions pinned in [src/motion_tool/frontend_versions.json](src/motion_tool/frontend_versions.json) and used unmodified (frozen).

| Model | Licence | Notes |
| --- | --- | --- |
| [PekingU/rtdetr_r50vd_coco_o365](https://huggingface.co/PekingU/rtdetr_r50vd_coco_o365) (RT-DETR person detector) | Apache-2.0 | The model card reports training on COCO 2017, with Objects365 pretraining. |
| [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple) (ViTPose-B pose estimator) | Apache-2.0 | The model card lists MS COCO (CC BY 4.0) and MPII (BSD) among its training data, along with AI Challenger, OCHuman and CrowdPose. |

## Dataset (not distributed)

[AthletePose3D](https://github.com/calvinyeungck/AthletePose3D) is used to train and evaluate the 3D model. It is licensed for non-commercial scientific research only, and may not be redistributed without the authors' written permission. The dataset is excluded from both distribution formats. The separate code-only source archive also excludes trained checkpoints; the local demo includes the E11 inference checkpoint for the local project demo. Cite the dataset when reporting results; see [CITATION.cff](CITATION.cff).

## Software in the desktop app

Installed through npm and Cargo when the app is built; see `app/package.json` and `app/src-tauri/Cargo.toml`.

| Component | Licence |
| --- | --- |
| [Tauri](https://tauri.app) and its dialog and opener plugins | MIT or Apache-2.0 |
| [Svelte](https://svelte.dev) and SvelteKit | MIT |
| [three.js](https://threejs.org) | MIT |
| [markdown-it](https://github.com/markdown-it/markdown-it) | MIT |
| [Schibsted Grotesk](https://fonts.google.com/specimen/Schibsted+Grotesk) via Fontsource | SIL Open Font License 1.1 |
| [tiny_http](https://github.com/tiny-http/tiny-http) | MIT or Apache-2.0 |
| [uuid](https://github.com/uuid-rs/uuid) | MIT or Apache-2.0 |

## Python dependencies

Installed through pip from `pyproject.toml`: PyTorch (BSD-3-Clause), Transformers (Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), Pillow (MIT-CMU), and the MCP Python SDK (MIT).
