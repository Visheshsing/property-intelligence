"""Shared paths and logger factory."""
import logging
import os
from pathlib import Path

# PROPERTY_ROOT lets tests and experiments run the whole pipeline in a scratch folder.
ROOT = Path(os.environ.get("PROPERTY_ROOT") or Path(__file__).resolve().parent.parent)
LOG_DIR = ROOT / "src" / "log"
EXTERNAL_DIR = ROOT / "data" / "external"
RAW_DIR = ROOT / "data" / "raw"
CLEANED_DIR = ROOT / "data" / "cleaned"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def make_logger(name: str, log_file: str) -> logging.Logger:
    """Console + file logger. Creates LOG_DIR; never adds duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(LOG_DIR / log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger
