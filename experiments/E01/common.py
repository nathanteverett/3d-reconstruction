"""Small shared helpers; raw video and labels remain local."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
AUDIT = ROOT / "analysis/data_audit_2026-11-30"
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
JOINT_NAMES = ["head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
               "right_knee", "left_ankle", "right_ankle"]
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (2, 4), (4, 6),
         (1, 7), (2, 8), (7, 8), (7, 9), (9, 11), (8, 10), (10, 12)]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def start_run(job_type, config):
    import wandb
    os.environ["WANDB_BASE_URL"] = config["wandb_base_url"]
    return wandb.init(entity=config["wandb_entity"], project=config["wandb_project"],
                      group="E01", job_type=job_type, name=f"E01-{job_type}",
                      config=config, mode="online", dir=str(HERE),
                      settings=wandb.Settings(disable_git=True, init_timeout=90))


def artifact(run, name, kind, files, metadata=None):
    import wandb
    a = wandb.Artifact(name, type=kind, metadata=metadata or {})
    for path in files:
        a.add_file(str(path), name=str(Path(path).relative_to(ROOT)))
    a = run.log_artifact(a)
    a.wait()
    return a.qualified_name


def freeze_inputs(run):
    plan = artifact(run, "e01-plan", "plan", [HERE / "PLAN.md", ROOT / "ROADMAP.md", HERE / "config.json"])
    paths = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    paths += sorted(HERE.glob("*.py")) + [HERE / "environment.lock.txt"]
    code = artifact(run, "e01-source", "code", paths)
    frontend = artifact(run, "e01-frontend", "model-manifest", [HERE / "frontend_versions.json"])
    return {"plan": plan, "source": code, "frontend": frontend}
