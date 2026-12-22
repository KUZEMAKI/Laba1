"""ЛР3, часть 1: статистика (распределение, бутстрап, гипотезы, корреляции)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

TARGET_COL = "obs_value"
GROUP_COL = "site_country"
DATE_COL = "obs_date"

PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_clean() -> pd.DataFrame:
    """Загружает очищенный набор из ЛР1."""
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, engine="pyarrow")


def distribution_summary(df: pd.DataFrame, col: str = TARGET_COL) -> dict:
    """Среднее, медиана, асимметрия в исходной шкале и после log1p (Таблица 2)."""
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s_log = np.log1p(s)
    return {
        "n": len(s),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "skew_raw": float(s.skew()),
        "skew_log1p": float(s_log.skew()),
    }


def bootstrap_median(
    values,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """95% бутстрап-интервал медианы (перцентили 2.5 и 97.5)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype="float64")
    arr = arr[~np.isnan(arr)]
    medians = np.empty(n_boot, dtype="float64")
    for i in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        medians[i] = np.median(sample)
    lo, hi = np.percentile(medians, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def plot_hist_log_panels(
    df: pd.DataFrame,
    col: str = TARGET_COL,
    out_path: str | Path | None = None,
) -> Path:
    """Две панели: гистограмма в обычном и в log1p-масштабе."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_01_hist_log.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = pd.to_numeric(df[col], errors="coerce").dropna()
    s_log = np.log1p(s)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(s, bins=50, color="steelblue")
    axes[0].set_title(f"Исходная шкала (skew={s.skew():.2f})")
    axes[0].set_xlabel(col)
    axes[0].set_ylabel("Число записей")

    axes[1].hist(s_log, bins=50, color="darkorange")
    axes[1].set_title(f"После log1p (skew={s_log.skew():.2f})")
    axes[1].set_xlabel(f"log1p({col})")
    axes[1].set_ylabel("Число записей")

    fig.suptitle("Распределение целевой переменной: обычный и логарифмический масштаб")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
