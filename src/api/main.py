"""Приложение FastAPI и маршруты сервиса (ЛР4)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import service
from src.api.schemas import Health

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружает витрину, модель и importance.json один раз при старте."""
    service.load()
    yield


app = FastAPI(
    title="Laba1: сервис GRQA DOC",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=Health, summary="Состояние сервиса")
def health() -> dict:
    return service.health()
