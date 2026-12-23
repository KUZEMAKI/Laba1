"""Тесты сервиса через TestClient (Таблица 4)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

VALID = {
    "site_country": "mexico",
    "lat_wgs84": 19.43,
    "lon_wgs84": -99.13,
    "upstream_basin_area": 9180.0,
    "obs_date": "2021-12-01",
    "site_name": "Rio Lerma at station",
    "obs_time": "12:00",
}


def test_health(api_env):
    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] is True
    assert body["n_rows"] == 100


def test_group_stats(api_env):
    with TestClient(app) as client:
        r = client.get("/groups/mexico/stats")
    assert r.status_code == 200
    body = r.json()
    assert body["group"] == "mexico"
    assert body["n"] == 60
    assert body["median"] is not None
    assert body["mean"] is not None
    assert body["missing_share"] > 0


def test_group_unknown(api_env):
    with TestClient(app) as client:
        r = client.get("/groups/unknown/stats")
    assert r.status_code == 404
    assert "detail" in r.json()


def test_top_limit(api_env):
    with TestClient(app) as client:
        r = client.get("/features/top", params={"limit": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["limit"] == 5
    assert len(body["features"]) == 5


def test_predict_ok(api_env):
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["prediction"], int)
    assert body["prediction"] in (0, 1)
    assert isinstance(body["probability"], float)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_invalid(api_env):
    bad = {**VALID, "lat_wgs84": 100}
    with TestClient(app) as client:
        r = client.post("/predict", json=bad)
    assert r.status_code == 422
    detail = r.json().get("detail")
    assert detail
    assert any("lat_wgs84" in str(item.get("loc", "")) for item in detail)


def test_predict_no_model(api_env):
    api_env["model_path"].unlink(missing_ok=True)
    with TestClient(app) as client:
        r = client.post("/predict", json=VALID)
    assert r.status_code == 503
    assert "Модель не загружена" in r.json().get("detail", "")
