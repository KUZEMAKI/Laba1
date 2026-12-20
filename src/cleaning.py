from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


@dataclass
class CleaningLog:
    stages: list[dict] = field(default_factory=list)

    def add(
        self,
        stage: str,
        before: int,
        after: int,
        removed: int = 0,
        changed: int = 0,
        note: str = "",
    ) -> dict:
        entry = {
            "stage": stage,
            "rows_before": int(before),
            "rows_after": int(after),
            "removed": int(removed),
            "changed": int(changed),
            "note": note,
        }
        self.stages.append(entry)
        return entry

    def to_json(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.stages, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def to_markdown(self) -> str:
        lines = [
            "| Этап | Строк до | Строк после | Удалено | Изменено | Примечание |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for s in self.stages:
            lines.append(
                f"| {s['stage']} | {s['rows_before']} | {s['rows_after']} | "
                f"{s['removed']} | {s['changed']} | {s['note']} |"
            )
        return "\n".join(lines) + "\n"


# ---------- Этапы ----------
def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
        .str.replace(r"[^\w]", "", regex=True)
        .str.replace(r"_+", "_", regex=True)
    )
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "obs_date" in df.columns:
        df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce")
    for c in [
        "lat_wgs84",
        "lon_wgs84",
        "obs_value",
        "source_obs_value",
        "upstream_basin_area",
        "source_obs_percentile",
        "site_ts_availability",
        "site_ts_quality",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def handle_hidden_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sentinels = {
        "нет данных",
        "н/д",
        "na",
        "n/a",
        "nan",
        "none",
        "-",
        "",
        "null",
        "нет",
    }
    for c in df.select_dtypes(include=["object", "string"]).columns:
        s = df[c].astype("string").str.strip().str.lower()
        df.loc[s.isin(sentinels), c] = pd.NA
    if "obs_date" in df.columns:
        df.loc[df["obs_date"] < pd.Timestamp("1900-01-01"), "obs_date"] = pd.NaT
    return df


def missing_analysis(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    na_pct = (df.isna().mean() * 100).round(2)
    out = pd.DataFrame({"missing_pct": na_pct}).sort_values(
        "missing_pct", ascending=False
    )
    out["non_null"] = df.notna().sum()
    out["null_count"] = df.isna().sum()
    return out.head(top_n)


def drop_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    before = len(df)
    df = df.drop_duplicates()
    removed_full = before - len(df)
    removed_key = 0
    if "obs_id" in df.columns:
        if "obs_date" in df.columns:
            df = df.sort_values("obs_date", na_position="first")
        before_key = len(df)
        df = df.drop_duplicates(subset=["obs_id"], keep="last")
        removed_key = before_key - len(df)
    return df, removed_full, removed_key


def normalize_categories(df: pd.DataFrame, min_freq: int = 10) -> pd.DataFrame:
    df = df.copy()
    cat_cols = [
        "site_country",
        "unit",
        "filtration",
        "detection_limit_flag",
        "param_code",
        "source_param_code",
        "param_form",
        "source_param_form",
        "source_unit",
        "obs_iqr_outlier",
        "obs_time_zone",
    ]
    for c in cat_cols:
        if c not in df.columns:
            continue
        s = (
            df[c]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        vc = s.value_counts()
        rare = vc[vc < min_freq].index
        s = s.where(~s.isin(rare), other="other")
        df[c] = s.astype("category")
    return df


def clean_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in [
        c
        for c in df.columns
        if any(k in c for k in ("comment", "remarks", "narrative"))
    ]:
        s = df[c].astype("string")
        s = s.str.replace(r"<[^>]+>", " ", regex=True)
        s = s.str.replace(r"\s+", " ", regex=True).str.strip()
        df[c] = s.mask(s.eq(""), pd.NA)
    return df


def normalize_units(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "unit" not in df.columns or "obs_value" not in df.columns:
        return df
    unit_map = {
        "mg/l": ("mg/l", 1.0),
        "mg l-1": ("mg/l", 1.0),
        "µg/l": ("mg/l", 0.001),
        "ug/l": ("mg/l", 0.001),
    }
    u = df["unit"].astype("string").str.lower()
    for key, (target, factor) in unit_map.items():
        mask = u.eq(key)
        df.loc[mask, "obs_value"] = (
            pd.to_numeric(df.loc[mask, "obs_value"], errors="coerce") * factor
        )
        df.loc[mask, "unit"] = target
    return df


def domain_constraints(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    df = df.copy()
    changed = 0
    for c, lo, hi in [("lat_wgs84", -90, 90), ("lon_wgs84", -180, 180)]:
        if c in df.columns:
            bad = (df[c] < lo) | (df[c] > hi)
            changed += int(bad.sum())
            df.loc[bad, c] = np.nan
    if "obs_value" in df.columns:
        bad_val = df["obs_value"] <= 0
        changed += int(bad_val.sum())
        df.loc[bad_val, "obs_value"] = np.nan
    if "obs_date" in df.columns:
        future = df["obs_date"] > pd.Timestamp.now()
        changed += int(future.sum())
        df.loc[future, "obs_date"] = pd.NaT
    return df, changed


def flag_outliers(df: pd.DataFrame, col: str = "obs_value") -> tuple[pd.DataFrame, int]:
    df = df.copy()
    if col not in df.columns:
        return df, 0
    s = pd.to_numeric(df[col], errors="coerce")
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask_iqr = (s < low) | (s > high)
    mean, std = s.mean(), s.std()
    mask_z = (
        (s - mean).abs() > 3 * std
        if std and not np.isnan(std)
        else pd.Series(False, index=s.index)
    )
    df["is_outlier"] = (mask_iqr | mask_z).fillna(False)
    return df, int(df["is_outlier"].sum())


# ---------- Старый запуск (для совместимости) ----------
def run_cleaning() -> None:
    df = pd.read_parquet(
        config.INTERIM_DIR / "grqa_slice_200k_optimized.parquet", engine="pyarrow"
    )
    log = CleaningLog()
    initial_rows = len(df)

    steps = [
        ("Нормализация имён столбцов", normalize_column_names),
        ("Приведение типов", coerce_types),
        ("Скрытые пропуски и невозможные даты", handle_hidden_missing),
    ]
    for name, fn in steps:
        b = len(df)
        df = fn(df)
        log.add(name, b, len(df))

    print(missing_analysis(df).to_string())

    b = len(df)
    df, rem_full, rem_key = drop_duplicates(df)
    log.add(
        "Удаление дубликатов",
        b,
        len(df),
        removed=rem_full + rem_key,
        note=f"полных={rem_full}, по obs_id={rem_key}",
    )

    b = len(df)
    df = normalize_categories(df)
    log.add(
        "Нормализация категорий", b, len(df), note="регистр, пробелы, редкие -> other"
    )

    b = len(df)
    df = clean_text_columns(df)
    log.add(
        "Очистка текстовых столбцов", b, len(df), note="разметка, пробелы, пустые -> NA"
    )

    b = len(df)
    df = normalize_units(df)
    log.add("Приведение единиц измерения", b, len(df), note="µg/l/ug/l -> mg/l")

    b = len(df)
    df, changed = domain_constraints(df)
    log.add(
        "Проверка предметных ограничений",
        b,
        len(df),
        changed=changed,
        note="lat/lon, obs_value>0, даты в будущем",
    )

    b = len(df)
    df, n_outliers = flag_outliers(df)
    log.add(
        "Флагирование выбросов (IQR + z-score)",
        b,
        len(df),
        note=f"выбросов={n_outliers}",
    )

    out_path = config.PROCESSED_DIR / "clean.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)

    docs = config.PROJECT_ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    log.to_json(docs / "step12_cleaning_log.json")
    (docs / "step12_cleaning_summary.md").write_text(
        log.to_markdown(), encoding="utf-8"
    )

    loss_pct = (initial_rows - len(df)) / initial_rows * 100 if initial_rows else 0
    summary = f"""
### Сводка очистки (было → стало)

- Исходно строк: **{initial_rows}**
- После очистки строк: **{len(df)}**
- Потеряно: **{initial_rows - len(df)} ({loss_pct:.2f}%)**
- Сохранено: `{out_path}`

{log.to_markdown()}
"""
    print(summary)
    (docs / "step12_overall_summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    run_cleaning()
