"""Pydantic-схемы запросов и ответов сервиса (ЛР4)."""

from __future__ import annotations

from pydantic import BaseModel


class Health(BaseModel):
    """Ответ GET /health."""

    status: str
    model_loaded: bool
    n_rows: int
    model_version: str | None = None
