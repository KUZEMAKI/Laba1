"""Pydantic-схемы запросов и ответов сервиса (ЛР4)."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, ConfigDict, Field


class Health(BaseModel):
    """Ответ GET /health."""

    status: str
    model_loaded: bool
    n_rows: int
    model_version: str | None = None


class GroupStats(BaseModel):
    """Ответ GET /groups/{name}/stats."""

    group: str
    n: int
    median: float | None
    mean: float | None
    missing_share: float


class FeatureImportanceItem(BaseModel):
    rank: int
    feature: str
    importance: float


class TopFeatures(BaseModel):
    """Ответ GET /features/top."""

    task: str
    limit: int
    features: list[FeatureImportanceItem]


class PredictIn(BaseModel):
    """Исходные поля записи для POST /predict."""

    model_config = ConfigDict(extra="forbid")

    site_country: str = Field(min_length=1, max_length=100)
    lat_wgs84: float = Field(ge=-90, le=90)
    lon_wgs84: float = Field(ge=-180, le=180)
    upstream_basin_area: float | None = Field(default=None, ge=0, le=1e8)
    obs_date: date
    site_name: str = Field(min_length=1, max_length=500)
    obs_time: str | None = Field(default=None, pattern=r"^\d{1,2}:\d{2}$")


class PredictOut(BaseModel):
    """Ответ POST /predict."""

    prediction: int
    probability: float
    model_version: str | None = None
