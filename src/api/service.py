"""Бизнес-логика сервиса: загрузка витрины/модели/важности и расчёты."""

from __future__ import annotations

import json
import logging
import math
import re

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
    """Загружает витрину, модель и importance.json один раз при старте."""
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
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "n_rows": len(_features) if _features is not None else 0,
        "model_version": _model_version,
    }


def model_ready() -> bool:
    return _model is not None


def load_errors() -> list[str]:
    return list(_load_errors)


def features_ready() -> bool:
    return _features is not None


def group_stats(name: str) -> dict | None:
    """Статистика по группе site_country: число, медиана, среднее, доля пропусков."""
    if _features is None:
        raise RuntimeError("Витрина не загружена")
    df = _features
    if "site_country" not in df.columns:
        raise RuntimeError("В витрине нет столбца site_country")

    part = df[df["site_country"].astype(str) == str(name)]
    if part.empty:
        return None

    s = pd.to_numeric(part["obs_value"], errors="coerce")
    n = len(part)
    missing = int(s.isna().sum())
    missing_share = float(missing / n) if n else 0.0

    median = float(s.median()) if n else None
    mean = float(s.mean()) if n else None
    if median is not None and math.isnan(median):
        median = None
    if mean is not None and math.isnan(mean):
        mean = None

    return {
        "group": str(name),
        "n": int(n),
        "median": median,
        "mean": mean,
        "missing_share": round(missing_share, 4),
    }


def top_features(limit: int = 10) -> dict:
    """Топ признаков из models/importance.json (берём classification)."""
    if _importance is None:
        raise RuntimeError("importance.json не загружен")

    items = None
    task = "classification"
    for key in ("classification", "regression"):
        if key in _importance and isinstance(_importance[key], list):
            items = _importance[key]
            task = key
            break
    if items is None:
        raise RuntimeError("В importance.json нет списков признаков")

    items_sorted = sorted(
        items, key=lambda d: float(d.get("importance", 0.0)), reverse=True
    )
    top = items_sorted[:limit]

    return {
        "task": task,
        "limit": limit,
        "features": [
            {
                "rank": i + 1,
                "feature": str(it.get("feature")),
                "importance": float(it.get("importance", 0.0)),
            }
            for i, it in enumerate(top)
        ],
    }


def _clean_text(text: str) -> str:
    s = str(text).lower().replace("ё", "е")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-zа-я0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_api_features(item) -> pd.DataFrame:
    """Строит 12 признаков из 7 исходных полей (так же, как при обучении)."""
    d = item.obs_date
    year = d.year
    month = d.month
    day_of_week = d.weekday()

    text = item.site_name or ""
    cleaned = _clean_text(text)
    text_len = len(text)
    word_count = len(cleaned.split()) if cleaned else 0
    has_water = int(
        bool(
            re.search(
                r"\b(?:river|stream|lake|lagoon|creek|canal|channel|basin|reservoir|estuary)\b",
                cleaned,
            )
        )
    )
    has_code = int(
        bool(re.search(r"(?:\b(?:19|20)\d{2}\b|\b[a-z]{2,6}\d{2,6}\b)", cleaned))
    )
    hour = float("nan")
    if item.obs_time:
        m = re.match(r"^(\d{1,2}):", item.obs_time)
        if m:
            hour = float(m.group(1))

    row = {
        "lat_wgs84": float(item.lat_wgs84),
        "lon_wgs84": float(item.lon_wgs84),
        "upstream_basin_area": (
            float(item.upstream_basin_area)
            if item.upstream_basin_area is not None
            else float("nan")
        ),
        "site_country": str(item.site_country),
        "year": float(year),
        "month": float(month),
        "day_of_week": float(day_of_week),
        "text_len": float(text_len),
        "word_count": float(word_count),
        "has_water_object": float(has_water),
        "has_year_or_code": float(has_code),
        "hour": hour,
    }
    return pd.DataFrame([row])


def predict(item) -> dict:
    """Предсказание класса is_outlier и вероятности."""
    if _model is None:
        raise RuntimeError("Модель не загружена")

    X = _build_api_features(item)
    pred = _model.predict(X)[0]
    proba = None
    if hasattr(_model, "predict_proba"):
        try:
            p = _model.predict_proba(X)[0]
            if len(p) == 2:
                proba = float(p[1])
            else:
                proba = float(max(p))
        except Exception:  # noqa: BLE001
            proba = None
    if proba is None:
        proba = float(pred)

    return {
        "prediction": int(pred),
        "probability": proba,
        "model_version": _model_version,
    }
