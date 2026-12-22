"""ЛР3, часть 2: временной ряд (сглаживание, декомпозиция, аномалии, переломы, ACF, прогноз)."""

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
GROUP_COL = "site_country"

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
        smooth_df.index,
        smooth_df["series"],
        color="lightgray",
        label="Исходный ряд",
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
    return seasonal_decompose(series, model="additive", period=period)


def plot_decomposition(
    parts,
    out_path: str | Path | None = None,
) -> Path:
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
        "count": len(outliers),
        "periods": periods,
        "median": med,
        "robust_std": spread,
    }


def change_points(
    series: pd.Series,
    w: int = WINDOW,
    top: int = 3,
) -> list[dict]:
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


def build_group_indices(
    df: pd.DataFrame,
    groups: list[str],
    group_col: str = GROUP_COL,
    date_col: str = DATE_COL,
    target_col: str = TARGET_COL,
    agg: str = "count",
    base_periods: int = 4,
) -> pd.DataFrame:
    """
    Индекс по группам: значение периода / среднее первых base_periods
    периодов * 100. Если первые периоды нулевые, база берётся по первым
    ненулевым значениям.
    """
    d = df[[group_col, date_col, target_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])
    d = d[d[group_col].isin(groups)]

    full_idx = pd.date_range(
        d[date_col].min().to_period("M").to_timestamp(),
        d[date_col].max().to_period("M").to_timestamp(),
        freq="MS",
    )

    out = {}
    for g, part in d.groupby(group_col):
        s_part = part.set_index(date_col).resample("MS")
        if agg == "count":
            ser = s_part.size()
        else:
            ser = s_part[target_col].median()
        ser = ser.reindex(full_idx, fill_value=0)

        base = ser.iloc[:base_periods].mean()
        if base == 0 or np.isnan(base):
            nonzero = ser[ser > 0]
            base = nonzero.iloc[:base_periods].mean() if len(nonzero) else np.nan
        if base and not np.isnan(base) and base != 0:
            out[g] = ser / base * 100.0

    res = pd.DataFrame(out)
    res.index.name = "period"
    return res


def plot_group_indices(
    index_df: pd.DataFrame,
    out_path: str | Path | None = None,
) -> Path:
    """Рисунок: индексы групп по месяцам."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_06_group_indices.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5))
    for col in index_df.columns:
        ax.plot(index_df.index, index_df[col], label=str(col))
    ax.axhline(100, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Период (месяц)")
    ax.set_ylabel("Индекс (100 = среднее первых 4 периодов)")
    ax.set_title("Сравнение групп по индексу")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def naive_forecasts(
    series: pd.Series,
    h: int = 6,
    season: int = PERIOD,
    k: int = 4,
) -> tuple[pd.Series, dict[str, np.ndarray]]:
    """Три наивных прогноза на хвосте h: last, seasonal, mean_k."""
    train, tail = series.iloc[:-h], series.iloc[-h:]
    last = np.repeat(train.iloc[-1], h)
    seasonal = train.iloc[-season:].to_numpy()[:h]
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return tail, {"last": last, "seasonal": seasonal, "mean_k": mean_k}


def mae(fact, pred) -> float:
    """Средний модуль ошибки."""
    f = np.asarray(fact, dtype="float64")
    p = np.asarray(pred, dtype="float64")
    return float(np.mean(np.abs(f - p)))


def mape(fact, pred) -> float:
    """Средняя относительная ошибка в процентах; nan, если в факте есть нули."""
    f = np.asarray(fact, dtype="float64")
    p = np.asarray(pred, dtype="float64")
    if np.any(f == 0):
        return float("nan")
    return float(np.mean(np.abs((f - p) / f)) * 100.0)


def evaluate_naive(
    series: pd.Series,
    h: int = 6,
    season: int = PERIOD,
    k: int = 4,
) -> dict:
    """MAE и MAPE для трёх наивных правил + информация о хвосте."""
    tail, preds = naive_forecasts(series, h=h, season=season, k=k)
    rows = []
    for name, pred in preds.items():
        rows.append(
            {
                "rule": name,
                "mae": mae(tail, pred),
                "mape": mape(tail, pred),
                "pred": [float(x) for x in pred],
            }
        )
    return {
        "h": h,
        "season": season,
        "k": k,
        "tail_periods": [p.strftime("%Y-%m") for p in tail.index],
        "tail_values": [float(x) for x in tail.to_numpy()],
        "has_zeros_in_tail": bool(np.any(tail.to_numpy() == 0)),
        "rows": rows,
    }


def plot_naive_forecast(
    series: pd.Series,
    h: int = 6,
    season: int = PERIOD,
    k: int = 4,
    context: int = 36,
    out_path: str | Path | None = None,
) -> Path:
    """
    Рисунок: фрагмент ряда, отложенный хвост и три наивных прогноза.
    context — сколько последних периодов показать на рисунке.
    """
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_07_naive_forecast.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tail, preds = naive_forecasts(series, h=h, season=season, k=k)
    start = max(0, len(series) - context)
    ctx = series.iloc[start:]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(ctx.index, ctx.values, color="black", label="Ряд (фрагмент)")
    ax.plot(
        tail.index,
        tail.values,
        color="red",
        marker="o",
        linewidth=2,
        label=f"Хвост (h={h})",
    )
    for name, pred in preds.items():
        ax.plot(
            tail.index,
            pred,
            marker="o",
            linestyle="--",
            label=f"Прогноз: {name}",
        )
    ax.set_xlabel("Период")
    ax.set_ylabel("Число записей")
    ax.set_title("Наивные прогнозы на отложенном хвосте")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
