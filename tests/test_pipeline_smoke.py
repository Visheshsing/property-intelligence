"""Runs every stage, in order, in a scratch folder (PROPERTY_ROOT) with the small PROPERTY_FAST setup.
Skipped when the raw CSVs are not present (they are not committed)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "external" / "flats - flats.csv"
STAGES = ["src/data/dataingetion.py", "src/data/datacleaning.py", "src/data/quality_stage.py",
          "src/features/featureeng.py", "src/models/train.py", "src/models/evaluation.py"]


@pytest.mark.skipif(not RAW.exists(), reason="raw data not present")
def test_pipeline_end_to_end(tmp_path):
    shutil.copytree(REPO / "data" / "external", tmp_path / "data" / "external")
    shutil.copy(REPO / "params.yaml", tmp_path / "params.yaml")
    env = {**os.environ, "PROPERTY_ROOT": str(tmp_path), "PROPERTY_FAST": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    for script in STAGES:
        run = subprocess.run([sys.executable, str(REPO / script)], env=env, cwd=tmp_path, capture_output=True, text=True)
        assert run.returncode == 0, f"{script} failed:\n{run.stderr[-1500:]}"
    for rel in ["metrics.json", "models/best_model.joblib", "reports/data_quality.json", "reports/model_card.json",
                "data/cleaned/projects_cleaned.csv"]:
        assert (tmp_path / rel).exists(), rel
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert 0.7 <= metrics["coverage_on_test"] <= 0.9
    assert metrics["best_model"] in {"ridge", "lightgbm"}  # fast mode trains two models only
