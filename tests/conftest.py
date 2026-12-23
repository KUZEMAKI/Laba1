"""Фикстура api_env: маленькая витрина, модель и importance.json для тестов."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# гарантируем импорт пакета src при запуске pytest из корня проекта
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import make_preprocessor


@pytest.fixture()
def api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """
    Создаёт мини-витрину (100 строк), мини-модель и importance.json,
    выставляет переменные окружения FEATURES_PATH / MODEL_PATH / IMPORTANCE_PATH.
    """
    features_path = tmp_path / "features.parquet"
    model_path = tmp_path / "classifier_api.joblib"
    importance_path = tmp_path / "importance.json"

    n = 100
    site_country = ["mexico"] * 60 + ["canada"] * 40
    obs_value = [1.0 + (i % 7) for i in range(n)]
    obs_value[3] = None
    obs_value[10] = None

    df_feat = pd.DataFrame(
        {
            "obs_id": [f"id_{i}" for i in range(n)],
            "site_country": site_country,
            "obs_value": obs_value,
        }
    )
    df_feat.to_parquet(features_path, index=False, engine="pyarrow")

    importance = {
        "classification": [
            {
                "rank": i + 1,
                "feature": f"f{i}",
                "importance": 1.0 / (i + 1),
            }
            for i in range(10)
        ]
    }
    importance_path.write_text(
        json.dumps(importance, ensure_ascii=False), encoding="utf-8"
    )

    num_cols = [
        "lat_wgs84",
        "lon_wgs84",
        "upstream_basin_area",
        "year",
        "month",
        "day_of_week",
        "text_len",
        "word_count",
        "has_water_object",
        "has_year_or_code",
        "hour",
    ]
    cat_cols = ["site_country"]

    X_min = pd.DataFrame(
        {
            "lat_wgs84": [19.0 + i * 0.01 for i in range(n)],
            "lon_wgs84": [-99.0 + i * 0.01 for i in range(n)],
            "upstream_basin_area": [1000.0 + i for i in range(n)],
            "site_country": site_country,
            "year": [2020.0] * n,
            "month": [1.0] * n,
            "day_of_week": [1.0] * n,
            "text_len": [10.0] * n,
            "word_count": [2.0] * n,
            "has_water_object": [0.0] * n,
            "has_year_or_code": [0.0] * n,
            "hour": [12.0] * n,
        }
    )
    y_min = pd.Series([0] * 80 + [1] * 20)

    pipe = Pipeline(
        [
            ("preprocessor", make_preprocessor(num_cols, cat_cols)),
            (
                "model",
                RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42),
            ),
        ]
    )
    pipe.fit(X_min, y_min)
    joblib.dump(pipe, model_path)

    monkeypatch.setenv("FEATURES_PATH", str(features_path))
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("IMPORTANCE_PATH", str(importance_path))

    return {
        "features_path": features_path,
        "model_path": model_path,
        "importance_path": importance_path,
    }
