"""US-1: the previous model is gone and nothing refers to it."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RETIRED_FILES = [
    "backend/model.py", "backend/master_app.py", "mastering_brain.pth", "feature_scaler.pkl",
    "training/build_dataset.py", "training/train_multi_target.py", "training/evaluate_model.py",
    "training/retrain_from_feedback.py", "training/corpus_config.py", "training/download_open_corpus.py",
]


def test_retired_files_are_absent():
    assert [name for name in RETIRED_FILES if (ROOT / name).exists()] == []
    assert list(ROOT.glob("mastering_brain*.pth")) == []


def test_no_code_refers_to_the_old_model():
    names = ("MasteringBrain", "master_app", "mastering_brain", "feature_scaler", "train_multi_target")
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True)
    offenders = []
    for name in listed.stdout.splitlines():
        path = ROOT / name
        if path == Path(__file__) or name.startswith((".claude/", "docs/")) or not path.is_file():
            continue
        if path.suffix in {".py", ".yml", ".toml", ".js", ".html", ".md", ".txt"} or path.name in {"Dockerfile", ".gitignore"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            offenders += [f"{name}: {word}" for word in names if word in text]
    assert offenders == []
