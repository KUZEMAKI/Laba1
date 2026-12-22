"""ЛР3, часть 2: временной ряд (сглаживание, декомпозиция, аномалии, переломы, ACF)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

from src import config

DATE_COL = "obs_date"
TARGET_COL = "obs_value"
PERIOD = 12  # месяц -> годовая сезонность
WINDOW = 12  # окно скользящего среднего (12 месяцев = 1 год)
ALPHA = 0.3  # параметр экспоненциального сглаживания
LAGS = 24  # до 2 периодов сезонности

PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_clean() -> pd.DataFrame:
    """Загружает очищенный набор из ЛР1."""
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, engine="pyarrow")


def build_monthly_series(df: pd.DataFrame) -> pd.Series:
    """Ряд по месяцам: число записей, пустые периоды = 0."""
    d = df[[DATE_COL]].copy()
    d[DATE_COL] = pd.to_datetime(d[DATE_COL], errors="coerce")
    d = d.dropna(subset=[DATE_COL])

    counts = d.set_index(DATE_COL).resample("MS").size()

    full_idx = pd.date_range(
        counts.index.min(),
        counts.index.max(),
        freq="MS",
    )
    counts = counts.reindex(full_idx, fill_value=0)
    counts.name = "records"
    return counts


def smooth_series(
    series: pd.Series,
    window: int = WINDOW,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    """Исходный ряд, скользящее среднее и экспоненциальное сглаживание."""
    return pd.DataFrame(
        {
            "series": series,
            "rolling_mean": series.rolling(window, center=True, min_periods=1).mean(),
            "ewm": series.ewm(alpha=alpha, adjust=False).mean(),
        }
    )


def plot_smoothed(
    smooth_df: pd.DataFrame,
    out_path: str | Path | None = None,
) -> Path:
    """Один рисунок: исходный ряд, скользящее среднее, EWM."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_04_series_smooth.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(
        smooth_df.index, smooth_df["series"], color="lightgray", label="Исходный ряд"
    )
    ax.plot(
        smooth_df.index,
        smooth_df["rolling_mean"],
        color="steelblue",
        label=f"Скользящее среднее (окно={WINDOW})",
    )
    ax.plot(
        smooth_df.index,
        smooth_df["ewm"],
        color="darkorange",
        label=f"EWM (alpha={ALPHA})",
    )
    ax.set_xlabel("Период (месяц)")
    ax.set_ylabel("Число записей")
    ax.set_title("Динамика по месяцам: исходный ряд и сглаживание")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def decompose(series: pd.Series, period: int = PERIOD):
    """Аддитивная декомпозиция ряда (period=12)."""
    parts = seasonal_decompose(series, model="additive", period=period)
    return parts


def plot_decomposition(parts, out_path: str | Path | None = None) -> Path:
    """Рисунок декомпозиции (тренд, сезонность, остаток)."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_05_decomposition.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(parts.observed.index, parts.observed, color="steelblue")
    axes[0].set_ylabel("Наблюдение")
    axes[1].plot(parts.trend.index, parts.trend, color="darkorange")
    axes[1].set_ylabel("Тренд")
    axes[2].plot(parts.seasonal.index, parts.seasonal, color="green")
    axes[2].set_ylabel("Сезонность")
    axes[3].plot(parts.resid.index, parts.resid, color="red")
    axes[3].set_ylabel("Остаток")
    axes[3].set_xlabel("Период")
    fig.suptitle("Декомпозиция ряда (аддитивная, period=12)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def residual_outliers(parts, k: float = 3.0) -> dict:
    """Выбросы по остатку: робастное отклонение 1.4826 * MAD."""
    resid = parts.resid.dropna()
    med = float(resid.median())
    mad = float((resid - med).abs().median())
    spread = 1.4826 * mad
    if spread == 0:
        spread = float(resid.std())
    mask = (resid - med).abs() > k * spread
    outliers = resid[mask]
    periods = [p.strftime("%Y-%m") for p in outliers.index]
    return {
        "count": int(len(outliers)),
        "periods": periods,
        "median": med,
        "robust_std": spread,
    }


def change_points(series: pd.Series, w: int = WINDOW, top: int = 3) -> list[dict]:
    """Кандидаты в точки перелома: сравнение средних до/после окна w."""
    vals = series.to_numpy(dtype="float64")
    idx = series.index
    results = []
    for i in range(w, len(vals) - w):
        before = vals[i - w : i].mean()
        after = vals[i : i + w].mean()
        diff = after - before
        results.append((idx[i], before, after, diff))
    results.sort(key=lambda t: abs(t[3]), reverse=True)
    top_res = []
    for period, before, after, diff in results[:top]:
        top_res.append(
            {
                "period": period.strftime("%Y-%m"),
                "before": float(before),
                "after": float(after),
                "diff": float(diff),
            }
        )
    return top_res


def acf_no_trend(series: pd.Series, nlags: int = LAGS) -> dict:
    """Автокорреляция по разностям (без тренда), до 2 сезонных периодов."""
    diff = series.diff().dropna()
    values = acf(diff, nlags=nlags, fft=False)
    best_lag = 0
    best_val = 0.0
    for lag in range(1, len(values)):
        if abs(values[lag]) > abs(best_val):
            best_val = float(values[lag])
            best_lag = lag
    return {
        "best_lag": best_lag,
        "best_acf": best_val,
        "all_acf": values.tolist(),
    }
