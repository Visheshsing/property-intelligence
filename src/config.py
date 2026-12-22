"""Typed access to params.yaml: bad values fail early with a clear message."""
import os
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from src.paths import ROOT

ModelName = Literal["ridge", "lightgbm", "xgboost", "catboost"]


class Source(BaseModel):
    file: str
    property_type: Literal["flat", "house", "plot"]


class DataCfg(BaseModel):
    default_city: str = "unknown"
    sources: list[Source]
    projects_file: str | None = None


class SplitCfg(BaseModel):
    test_size: float = Field(0.15, gt=0, lt=0.5)
    calib_size: float = Field(0.15, gt=0, lt=0.5)
    seed: int = 42

    @model_validator(mode="after")
    def _leave_room_for_training(self):
        if self.test_size + self.calib_size >= 0.8:
            raise ValueError("test_size + calib_size must be below 0.8 so there is data left to train on")
        return self


class TuningCfg(BaseModel):
    n_trials: int = Field(30, ge=1)
    cv_folds: int = Field(3, ge=2)
    seed: int = 42


class ConformalCfg(BaseModel):
    coverage: float = Field(0.8, gt=0, lt=1)  # the wide range
    core_coverage: float = Field(0.5, gt=0, lt=1)  # the tighter "most likely" range


class Config(BaseModel):
    data: DataCfg
    split: SplitCfg = SplitCfg()
    tuning: TuningCfg = TuningCfg()
    models: list[ModelName]
    conformal: ConformalCfg = ConformalCfg()


def load_config() -> Config:
    """Read params.yaml. PROPERTY_FAST=1 selects a small, quick setup (2 models, 2 trials) for smoke tests."""
    raw = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    if os.environ.get("PROPERTY_FAST"):
        raw["models"] = raw["models"][:2]
        raw["tuning"] = {**raw.get("tuning", {}), "n_trials": 2, "cv_folds": 2}
    return Config.model_validate(raw)
