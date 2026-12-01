"""Pin and cache public frozen front-end weights; does not train any model."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
from huggingface_hub import HfApi, snapshot_download


def main():
    directory = ROOT / "experiments/E01"
    config = json.loads((directory / "config.json").read_text())
    pins = {}
    for key in ["person_model", "pose_model"]:
        name = config[key]
        revision = HfApi().model_info(name).sha
        print(f"Caching {name} at {revision}", flush=True)
        snapshot_download(name, revision=revision,
                          allow_patterns=["*.json", "*.safetensors"], max_workers=2)
        pins[key] = {"name": name, "revision": revision}
    (directory / "frontend_versions.json").write_text(json.dumps(pins, indent=2) + "\n")
    print("Frozen front-end weights cached and pinned.", flush=True)


if __name__ == "__main__":
    main()
