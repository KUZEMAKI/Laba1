from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

TARGET_COL = "obs_value"
DATE_COL = "obs_date"
GROUP_COL = "site_country"
PERIOD = "M"  # месяц

PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_clean() -> pd.DataFrame:
    """Загружает очищенный набор из ЛР1."""
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, engine="pyarrow")


def target_summary(df: pd.DataFrame, col: str = TARGET_COL) -> dict:
    """Сводка целевой переменной (Таблица 1)."""
    s = pd.to_numeric(df[col], errors="coerce")
    return {
        "n_obs": len(df),
        "n_missing": int(df[col].isna().sum()),
        "min": float(s.min()),
        "q1": float(s.quantile(0.25)),
        "median": float(s.median()),
        "mean": float(s.mean()),
        "q3": float(s.quantile(0.75)),
        "max": float(s.max()),
        "skew": float(s.skew()),
    }


def plot_target_hist(
    df: pd.DataFrame,
    col: str = TARGET_COL,
    out_path: str | Path | None = None,
) -> Path:
    """Гистограмма целевой переменной."""
    if out_path is None:
        out_path = PLOTS_DIR / "01_hist.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = pd.to_numeric(df[col], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(s, bins=40)
    ax.set_xlabel("Целевая переменная: obs_value (DOC)")
    ax.set_ylabel("Число записей")
    ax.set_title("Распределение концентрации DOC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def monthly_series(
    df: pd.DataFrame,
    date_col: str = DATE_COL,
    target_col: str = TARGET_COL,
    freq: str = "M",
) -> pd.DataFrame:
    """
    Ряд по месяцам: число записей, медиана и среднее цели.
    Пустые периоды сохраняются с нулевым числом записей.
    """
    d = df[[date_col, target_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])

    # Полный календарь от минимальной до максимальной даты
    full_idx = pd.date_range(
        d[date_col].min().to_period("M").to_timestamp(),
        d[date_col].max().to_period("M").to_timestamp(),
        freq="MS",
    )

    g = d.groupby(pd.Grouper(key=date_col, freq="MS"))
    res = g.agg(
        n=(target_col, "size"),
        median=(target_col, "median"),
        mean=(target_col, "mean"),
    )
    res = res.reindex(full_idx)
    res["n"] = res["n"].fillna(0).astype(int)
    res.index.name = "period"
    return res.reset_index()


def plot_monthly_series(
    series: pd.DataFrame,
    out_path: str | Path | None = None,
) -> Path:
    """Ряд по датам: число записей и медиана цели."""
    if out_path is None:
        out_path = PLOTS_DIR / "03_series.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(series["period"], series["n"], color="steelblue", label="Число записей")
    ax1.set_xlabel("Период (месяц)")
    ax1.set_ylabel("Число записей", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(
        series["period"], series["median"], color="darkorange", label="Медиана DOC"
    )
    ax2.set_ylabel("Медиана obs_value", color="darkorange")
    ax2.tick_params(axis="y", labelcolor="darkorange")

    ax1.set_title("Динамика по месяцам: число записей и медиана DOC")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
