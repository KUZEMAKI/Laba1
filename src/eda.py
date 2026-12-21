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
