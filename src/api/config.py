"""Настройки API: пути к витрине, модели и importance.json из переменных окружения."""

from __future__ import annotations

import os
from pathlib import Path

from src import config as project_config

DEFAULT_FEATURES_PATH = project_config.PROCESSED_DIR / "features.parquet"
DEFAULT_MODEL_PATH = project_config.PROJECT_ROOT / "models" / "classifier_api.joblib"
DEFAULT_IMPORTANCE_PATH = project_config.PROJECT_ROOT / "models" / "importance.json"

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))


def features_path() -> Path:
    """Путь к витрине признаков (FEATURES_PATH или значение по умолчанию)."""
    return Path(os.getenv("FEATURES_PATH", str(DEFAULT_FEATURES_PATH)))


def model_path() -> Path:
    """Путь к сохранённой модели (MODEL_PATH или значение по умолчанию)."""
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def importance_path() -> Path:
    """Путь к файлу важности признаков (IMPORTANCE_PATH или значение по умолчанию)."""
    return Path(os.getenv("IMPORTANCE_PATH", str(DEFAULT_IMPORTANCE_PATH)))
