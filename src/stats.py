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


from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def hypothesis_1_mannwhitney(
    df: pd.DataFrame,
    group_a: str,
    group_b: str,
    col: str = TARGET_COL,
    group_col: str = GROUP_COL,
) -> dict:
    """Гипотеза 1: две группы, тест Манна-Уитни + разность медиан."""
    a = pd.to_numeric(df.loc[df[group_col] == group_a, col], errors="coerce").dropna()
    b = pd.to_numeric(df.loc[df[group_col] == group_b, col], errors="coerce").dropna()
    stat, pval = mannwhitneyu(a, b, alternative="two-sided")
    med_a, med_b = float(a.median()), float(b.median())
    return {
        "group_a": group_a,
        "group_b": group_b,
        "n_a": len(a),
        "n_b": len(b),
        "median_a": med_a,
        "median_b": med_b,
        "diff_median": med_a - med_b,
        "u_stat": float(stat),
        "p_value": float(pval),
    }


def hypothesis_2_kruskal_holm(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    col: str = TARGET_COL,
    top_n: int = 10,
) -> dict:
    """Гипотеза 2: Краскел-Уоллис + попарные Манна-Уитни с поправкой Холма."""
    top_groups = df[group_col].value_counts().head(top_n).index.tolist()
    parts = df[df[group_col].isin(top_groups)].dropna(subset=[col])
    groups = {
        g: pd.to_numeric(
            parts.loc[parts[group_col] == g, col], errors="coerce"
        ).dropna()
        for g in top_groups
    }
    groups = {g: s for g, s in groups.items() if len(s) > 0}

    kw_stat, kw_p = kruskal(*groups.values())

    names = list(groups.keys())
    pairs = [
        (names[i], names[j])
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]
    raw_p = []
    pair_stats = []
    for a, b in pairs:
        stat, p = mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        raw_p.append(p)
        pair_stats.append({"a": a, "b": b, "u": float(stat), "p_raw": float(p)})

    reject, adj, _, _ = multipletests(raw_p, method="holm")
    n_sig = int(reject.sum())

    return {
        "top_n": top_n,
        "groups": names,
        "kw_stat": float(kw_stat),
        "kw_p": float(kw_p),
        "n_pairs": len(pairs),
        "n_significant_holm": n_sig,
        "pairs": pair_stats,
        "holm_reject": reject.tolist(),
        "holm_adj_p": adj.tolist(),
    }


def hypothesis_3_proportions(
    df: pd.DataFrame,
    flag_col: str = "is_outlier",
    date_col: str = DATE_COL,
    split_date: str = "2000-01-01",
) -> dict:
    """Гипотеза 3: z-тест для двух долей до/после даты."""
    d = df[[date_col, flag_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])
    flag = pd.to_numeric(d[flag_col], errors="coerce").fillna(0).astype(bool)

    before = flag[d[date_col] < pd.Timestamp(split_date)]
    after = flag[d[date_col] >= pd.Timestamp(split_date)]

    n1, n2 = len(before), len(after)
    c1, c2 = int(before.sum()), int(after.sum())
    p1 = c1 / n1 if n1 else float("nan")
    p2 = c2 / n2 if n2 else float("nan")

    count = np.array([c1, c2])
    nobs = np.array([n1, n2])
    zstat, pval = proportions_ztest(count, nobs)

    return {
        "split_date": split_date,
        "n_before": n1,
        "n_after": n2,
        "p_before": p1,
        "p_after": p2,
        "diff_pp": (p1 - p2) * 100.0,
        "z_stat": float(zstat),
        "p_value": float(pval),
    }
