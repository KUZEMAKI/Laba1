"""Приложение FastAPI и маршруты сервиса (ЛР4)."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api import service
from src.api.schemas import (
    GroupStats,
    Health,
    PredictIn,
    PredictOut,
    TopFeatures,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("lr4.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="Laba1: сервис GRQA DOC",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    logger.info(
        "%s %s -> %s %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        duration,
    )
    return response


@app.get("/health", response_model=Health, summary="Состояние сервиса")
def health() -> dict:
    return service.health()


@app.get(
    "/groups/{name}/stats",
    response_model=GroupStats,
    summary="Статистика по группе",
)
def group_stats(name: str) -> dict:
    if not service.features_ready():
        raise HTTPException(503, "Витрина не загружена")
    try:
        res = service.group_stats(name)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    if res is None:
        raise HTTPException(404, f"Группа '{name}' не найдена")
    return res


@app.get(
    "/features/top",
    response_model=TopFeatures,
    summary="Топ признаков",
)
def features_top(limit: int = Query(10, ge=1, le=50)) -> dict:
    try:
        return service.top_features(limit)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/predict", response_model=PredictOut, summary="Предсказание")
def predict(item: PredictIn) -> dict:
    if not service.model_ready():
        raise HTTPException(503, "Модель не загружена, см. README, раздел «Данные»")
    try:
        return service.predict(item)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc




@app.get("/health", response_model=Health, summary="Состояние сервиса")
def health() -> dict:
    time.sleep(5)  # ВРЕМЕННО для проверки
    return service.health()
