"""Repo hygiene: ownership, no leftover traces of the original clone, no legacy scaffolding."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"venv", ".git", "data", "mlruns", ".dvc_cache", ".superpowers", "__pycache__", ".pytest_cache",
             "models", "node_modules", ".ruff_cache"}
SKIP_FILES = {"test_repo_hygiene.py"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".yaml", ".yml", ".json", ".cfg", ".ini", ".rst", ".ipynb", ".html", ""}
# Built from pieces so this file does not trip its own check.
FORBIDDEN = ["md" + "altafshekh", "alt" + "af"]


def _text_files():
    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts) or rel.parts[:2] == ("docs", "superpowers"):
            continue
        if path.is_file() and path.name not in SKIP_FILES and path.suffix.lower() in TEXT_SUFFIXES:
            yield path


def test_no_friend_traces():
    hits = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        hits += [f"{path.relative_to(ROOT)}: {word}" for word in FORBIDDEN if word in text]
    assert not hits, hits


def test_author_is_vishesh():
    assert "Vishesh Singh" in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "Vishesh Singh" in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_no_legacy_files():
    for name in ["notebooks", "setup.py", "src.egg-info", "tox.ini", "requirements.txt"]:
        assert not (ROOT / name).exists(), name


def test_readme_numbers_match_metrics():
    import json
    metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    best = metrics["models"][metrics["best_model"]]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for needle in (f"{best['test_mdape']:.1%}", f"{best['test_mae_cr'] * 100:.0f}", f"{metrics['baseline_mae_cr'] * 100:.0f}",
                   f"{metrics['coverage_on_test']:.1%}", f"{metrics['baseline_mdape']:.1%}"):
        assert needle in readme, needle
