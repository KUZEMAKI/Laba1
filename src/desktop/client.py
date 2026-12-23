"""HTTP-клиент сервиса FastAPI для десктопного окна (ЛР4)."""

from __future__ import annotations

import os

import httpx


class ApiError(Exception):
    """Ошибка обращения к сервису с понятным человеку текстом."""


class ApiClient:
    """Клиент четырёх методов сервиса: health, group_stats, top_features, predict."""

    def __init__(self, base_url: str | None = None, timeout: float = 5.0) -> None:
        if base_url is None:
            base_url = os.getenv("API_URL", "http://127.0.0.1:8000")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs) -> dict:
        url = self.base_url + path
        try:
            response = httpx.request(method, url, timeout=self.timeout, **kwargs)
        except httpx.ConnectError:
            raise ApiError(
                f"Сервер {self.base_url} недоступен. "
                "Запустите сервис: poetry run uvicorn src.api.main:app --port 8000"
            ) from None
        except httpx.TimeoutException:
            raise ApiError(
                f"Сервер не ответил за {self.timeout:.0f} с ({self.base_url}{path})"
            ) from None
        except httpx.HTTPError as exc:
            raise ApiError(f"Ошибка сети: {exc}") from None

        if response.status_code >= 400:
            detail = ""
            try:
                data = response.json()
                detail = data.get("detail", "")
            except Exception:  # noqa: BLE001
                detail = response.text[:200]

            if isinstance(detail, list):
                fields = []
                for item in detail:
                    if isinstance(item, dict):
                        loc = item.get("loc", [])
                        msg = item.get("msg", "")
                        fields.append(f"{loc[-1] if loc else '?'}: {msg}")
                    else:
                        fields.append(str(item))
                detail = "неверные поля: " + "; ".join(fields)

            raise ApiError(f"Ошибка {response.status_code}: {detail}")

        try:
            return response.json()
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f"Некорректный ответ сервиса: {exc}") from None

    def health(self) -> dict:
        return self._request("GET", "/health")

    def group_stats(self, name: str) -> dict:
        return self._request("GET", f"/groups/{name}/stats")

    def top_features(self, limit: int = 10) -> dict:
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict) -> dict:
        return self._request("POST", "/predict", json=payload)
