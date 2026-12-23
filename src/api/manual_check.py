"""Автоматическая проверка методов сервиса (замена ручной проверки в /docs)."""

from __future__ import annotations

import json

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


def short_json(resp, n: int = 220) -> str:
    try:
        text = json.dumps(resp.json(), ensure_ascii=False)
    except Exception:  # noqa: BLE001
        text = resp.text
    return text if len(text) <= n else text[:n] + "…"


def main() -> None:
    rows = []
    with TestClient(app) as client:
        # 1. GET /health
        r = client.get("/health")
        rows.append(("GET /health", r.status_code, short_json(r)))

        # 2. GET /groups/{известная}/stats
        r = client.get("/groups/mexico/stats")
        rows.append(("GET /groups/mexico/stats", r.status_code, short_json(r)))

        # 3. GET /groups/{неизвестная}/stats
        r = client.get("/groups/unknown/stats")
        rows.append(("GET /groups/unknown/stats", r.status_code, short_json(r)))

        # 4. GET /features/top?limit=5
        r = client.get("/features/top", params={"limit": 5})
        rows.append(("GET /features/top?limit=5", r.status_code, short_json(r)))

        # 5. POST /predict, верное тело
        r = client.post("/predict", json=VALID)
        rows.append(("POST /predict, верное тело", r.status_code, short_json(r)))

        # 6. POST /predict, отрицательное число
        bad_area = {**VALID, "upstream_basin_area": -5}
        r = client.post("/predict", json=bad_area)
        rows.append(
            ("POST /predict, отрицательное число", r.status_code, short_json(r))
        )

        # 7. POST /predict, лишнее поле
        extra = {**VALID, "extra_field": 1}
        r = client.post("/predict", json=extra)
        rows.append(("POST /predict, лишнее поле", r.status_code, short_json(r)))

    print("| Запрос | Код | Фрагмент ответа |")
    print("|---|---:|---|")
    for name, code, body in rows:
        body = body.replace("|", "\\|")
        print(f"| {name} | {code} | `{body}` |")


if __name__ == "__main__":
    main()
