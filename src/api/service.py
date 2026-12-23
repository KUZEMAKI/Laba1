"""Бизнес-логика сервиса: загрузка витрины/модели/важности и расчёты."""

from __future__ import annotations

import json
import logging

import joblib
import pandas as pd

from src.api import config

logger = logging.getLogger("lr4.api")

_features: pd.DataFrame | None = None
_model = None
_importance: dict | None = None
_model_version: str | None = None
_load_errors: list[str] = []


def load() -> None:
    """
    Загружает витрину, модель и importance.json один раз при старте сервиса.
    Не падает при отсутствии модели: /health вернёт model_loaded=false,
    /predict — 503.
    """
    global _features, _model, _importance, _model_version, _load_errors

    _load_errors = []

    fpath = config.features_path()
    try:
        _features = pd.read_parquet(fpath, engine="pyarrow")
        logger.info("Витрина загружена: %s, строк %d", fpath, len(_features))
    except Exception as exc:  # noqa: BLE001
        _features = None
        _load_errors.append(f"features: {fpath}: {exc}")
        logger.error("Не удалось загрузить витрину %s: %s", fpath, exc)

    mpath = config.model_path()
    try:
        _model = joblib.load(mpath)
        stat = mpath.stat()
        _model_version = f"{mpath.stem}@{int(stat.st_mtime)}"
        logger.info("Модель загружена: %s (%s)", mpath, _model_version)
    except Exception as exc:  # noqa: BLE001
        _model = None
        _model_version = None
        _load_errors.append(f"model: {mpath}: {exc}")
        logger.error("Не удалось загрузить модель %s: %s", mpath, exc)

    ipath = config.importance_path()
    try:
        _importance = json.loads(ipath.read_text(encoding="utf-8"))
        logger.info("importance.json загружен: %s", ipath)
    except Exception as exc:  # noqa: BLE001
        _importance = None
        _load_errors.append(f"importance: {ipath}: {exc}")
        logger.error("Не удалось загрузить %s: %s", ipath, exc)


def health() -> dict:
    """Данные для GET /health."""
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "n_rows": len(_features) if _features is not None else 0,
        "model_version": _model_version,
    }


def model_ready() -> bool:
    """Готова ли модель отвечать на /predict."""
    return _model is not None


def load_errors() -> list[str]:
    """Список ошибок загрузки (для логов/отладки, наружу не отдаётся)."""
    return list(_load_errors)
