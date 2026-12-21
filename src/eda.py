from __future__ import annotations

import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
) -> pd.DataFrame:
    """
    Ряд по месяцам: число записей, медиана и среднее цели.
    Пустые периоды сохраняются с нулевым числом записей.
    """
    d = df[[date_col, target_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])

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


def group_aggregates(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    target_col: str = TARGET_COL,
    rare_threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Агрегаты по группам: число, медиана, среднее, доля пропусков цели.
    Возвращает таблицу, отсортированную по числу записей по убыванию.
    """
    n = len(df)
    g = df.groupby(group_col, dropna=False)
    res = g.agg(
        n=(target_col, "size"),
        median=(target_col, "median"),
        mean=(target_col, "mean"),
        missing=(target_col, lambda s: s.isna().sum()),
    ).reset_index()
    res["missing_share"] = (res["missing"] / res["n"]).round(4)
    res["share"] = (res["n"] / n).round(4)
    res["is_rare"] = res["share"] < rare_threshold
    res = res.sort_values("n", ascending=False).reset_index(drop=True)
    return res


def plot_group_bar(
    agg: pd.DataFrame,
    group_col: str = GROUP_COL,
    out_path: str | Path | None = None,
) -> Path:
    """Столбчатая диаграмма: число записей по группам, редкие -> «прочие»."""
    if out_path is None:
        out_path = PLOTS_DIR / "04_group_bar.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    d = agg.copy()
    d["group_plot"] = d[group_col].astype(str)
    rare_mask = d["is_rare"]
    if rare_mask.any():
        rare_sum = d.loc[rare_mask, "n"].sum()
        d = d.loc[~rare_mask, ["group_plot", "n"]].copy()
        d = pd.concat(
            [d, pd.DataFrame([{"group_plot": "прочие", "n": rare_sum}])],
            ignore_index=True,
        )
    else:
        d = d[["group_plot", "n"]].copy()

    d = d.sort_values("n", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(d["group_plot"], d["n"], color="steelblue")
    ax.set_xlabel("Группа (страна)")
    ax.set_ylabel("Число записей")
    ax.set_title("Число записей по странам (редкие объединены в «прочие»)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def pivot_median(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    date_col: str = DATE_COL,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """
    Сводная таблица: строки — группы, столбцы — годы, ячейка — медиана цели.
    Пустые ячейки остаются NaN (отсутствие записей).
    """
    d = df[[group_col, date_col, target_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d = d.dropna(subset=[date_col])
    d["year"] = d[date_col].dt.year
    pv = d.pivot_table(
        index=group_col,
        columns="year",
        values=target_col,
        aggfunc="median",
    )
    return pv


def plot_pivot_heatmap(
    pv: pd.DataFrame,
    out_path: str | Path | None = None,
) -> Path:
    """Тепловая карта сводной таблицы (медиана цели по группам и годам)."""
    if out_path is None:
        out_path = PLOTS_DIR / "05_heatmap.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    im = ax.imshow(pv.values, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_yticks(range(len(pv.index)))
    ax.set_yticklabels(pv.index.astype(str))
    ax.set_xticks(range(len(pv.columns)))
    ax.set_xticklabels([str(c) for c in pv.columns], rotation=90)
    ax.set_xlabel("Год")
    ax.set_ylabel("Страна")
    ax.set_title("Медиана obs_value (DOC) по странам и годам")
    fig.colorbar(im, ax=ax, label="Медиана obs_value")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def anomalies_iqr(
    df: pd.DataFrame,
    col: str = TARGET_COL,
) -> tuple[pd.Series, int, tuple[float, float]]:
    """Правило 1: межквартильный размах (1.5 * IQR)."""
    s = pd.to_numeric(df[col], errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = ((s < low) | (s > high)).fillna(False)
    return mask, int(mask.sum()), (float(low), float(high))


def anomalies_zscore(
    df: pd.DataFrame,
    col: str = TARGET_COL,
    threshold: float = 3.0,
) -> tuple[pd.Series, int]:
    """Правило 2: модуль z-оценки больше порога (по умолчанию 3)."""
    s = pd.to_numeric(df[col], errors="coerce")
    mean, std = s.mean(), s.std()
    if std and not np.isnan(std):
        z = (s - mean) / std
    else:
        z = pd.Series(np.nan, index=s.index)
    mask = (z.abs() > threshold).fillna(False)
    return mask, int(mask.sum())


def compare_anomaly_rules(
    df: pd.DataFrame,
    col: str = TARGET_COL,
    z_threshold: float = 3.0,
) -> dict:
    """Сопоставление двух правил аномалий (Таблица 4)."""
    n = len(df)
    m_iqr, cnt_iqr, bounds = anomalies_iqr(df, col)
    m_z, cnt_z = anomalies_zscore(df, col, z_threshold)
    both = m_iqr & m_z
    cnt_both = int(both.sum())

    return {
        "n": n,
        "iqr_count": cnt_iqr,
        "iqr_share": round(cnt_iqr / n, 4),
        "iqr_bounds": bounds,
        "z_count": cnt_z,
        "z_share": round(cnt_z / n, 4),
        "both_count": cnt_both,
        "both_share": round(cnt_both / n, 4),
        "mask_iqr": m_iqr,
        "mask_z": m_z,
        "mask_both": both,
    }


def mean_loop(values) -> float:
    """Среднее циклом Python (пропуски NaN пропускаются)."""
    total = 0.0
    count = 0
    for value in values:
        if not math.isnan(value):
            total += float(value)
            count += 1
    return total / count if count else float("nan")


def mean_numpy(values) -> float:
    """Среднее средствами numpy."""
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values, repeats: int = 3) -> float:
    """Медиана времени по repeats повторам; первый прогон — разогрев."""
    func(values)
    marks = []
    for _ in range(repeats):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[repeats // 2]


def benchmark_loop_vs_numpy(
    df: pd.DataFrame,
    col: str = TARGET_COL,
) -> dict:
    """Сравнение цикла и numpy на одних и тех же значениях (Таблица 5)."""
    values = df[col].to_numpy()
    v_loop = mean_loop(values)
    v_numpy = mean_numpy(values)
    assert abs(v_loop - v_numpy) < 1e-9, "Результаты не совпали"

    t_loop = median_seconds(mean_loop, values)
    t_numpy = median_seconds(mean_numpy, values)

    return {
        "n_values": len(values),
        "value_loop": v_loop,
        "value_numpy": v_numpy,
        "t_loop": t_loop,
        "t_numpy": t_numpy,
        "ratio": t_loop / t_numpy if t_numpy else float("nan"),
    }


def plot_target_by_group(
    df: pd.DataFrame,
    group_col: str = GROUP_COL,
    target_col: str = TARGET_COL,
    out_path: str | Path | None = None,
    top_n: int = 15,
) -> Path:
    """Цель в разрезе групп (boxplot по top-N странам)."""
    if out_path is None:
        out_path = PLOTS_DIR / "02_by_group.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    top = df[group_col].value_counts().head(top_n).index
    data = [
        pd.to_numeric(df.loc[df[group_col] == g, target_col], errors="coerce").dropna()
        for g in top
    ]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot(data, vert=True, showfliers=False)
    ax.set_xticklabels([str(g) for g in top], rotation=45, ha="right")
    ax.set_xlabel("Группа (страна)")
    ax.set_ylabel("obs_value (DOC)")
    ax.set_title("Распределение DOC по странам (top-15, без выбросов)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_anomalies(
    df: pd.DataFrame,
    res: dict,
    col: str = TARGET_COL,
    out_path: str | Path | None = None,
) -> Path:
    """Отметка аномалий на распределении цели."""
    if out_path is None:
        out_path = PLOTS_DIR / "06_anomalies.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = pd.to_numeric(df[col], errors="coerce")
    mask_iqr = res["mask_iqr"].to_numpy()
    mask_z = res["mask_z"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(s, bins=60, color="lightsteelblue", label="все значения")
    ax.hist(s[mask_iqr], bins=60, color="orange", alpha=0.7, label="IQR")
    ax.hist(s[mask_z], bins=60, color="red", alpha=0.7, label="z > 3")
    ax.set_xlabel("obs_value (DOC)")
    ax.set_ylabel("Число записей")
    ax.set_title("Отметка аномалий на распределении цели")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
