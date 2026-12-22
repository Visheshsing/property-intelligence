import pytest
from pydantic import ValidationError

from src.config import Config, load_config


def test_defaults_from_params_yaml():
    cfg = load_config()
    assert cfg.tuning.n_trials == 30
    assert cfg.tuning.cv_folds == 3
    assert cfg.split.test_size == 0.15 and cfg.split.calib_size == 0.15
    assert cfg.models == ["ridge", "lightgbm", "xgboost", "catboost"]
    assert cfg.conformal.coverage == 0.8
    assert cfg.data.sources[0].property_type == "flat"


def test_invalid_coverage_rejected():
    raw = load_config().model_dump()
    raw["conformal"]["coverage"] = 1.5
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_unknown_model_rejected():
    raw = load_config().model_dump()
    raw["models"] = ["ridge", "magic"]
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_split_sizes_must_leave_room_for_training():
    raw = load_config().model_dump()
    raw["split"]["test_size"] = 0.6
    raw["split"]["calib_size"] = 0.5
    with pytest.raises(ValidationError):
        Config.model_validate(raw)


def test_fast_mode_shrinks_the_run(monkeypatch):
    monkeypatch.setenv("PROPERTY_FAST", "1")
    cfg = load_config()
    assert cfg.models == ["ridge", "lightgbm"] and cfg.tuning.n_trials == 2 and cfg.tuning.cv_folds == 2
