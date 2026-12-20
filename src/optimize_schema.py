import gc
import json
import statistics
import time
from pathlib import Path

import pandas as pd

from src import config

BASELINE_PARQUET = config.INTERIM_DIR / "grqa_slice_200k.parquet"
CSV_SLICE = config.INTERIM_SLICE_FILE
OPTIMIZED_PARQUET = config.INTERIM_DIR / "grqa_slice_200k_optimized.parquet"

DOCS_DIR = config.PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def median_time(fn, repeats: int = 3) -> float:
    times = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
        del res
        gc.collect()
    return statistics.median(times)


def mb(path: Path) -> float:
    return round(path.stat().st_size / (1024**2), 2)


def apply_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, dtype in config.OPTIMIZED_SCHEMA.items():
        if col not in out.columns:
            continue
        if dtype == "category":
            out[col] = out[col].astype("category")
        elif dtype == "datetime64":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif dtype == "string":
            out[col] = out[col].astype("string")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(dtype)
    return out


def group_time(df: pd.DataFrame) -> float:
    # Группировка по категориальному/строковому country (подсчёт записей)
    return median_time(lambda: df.groupby(config.GROUP_COL, observed=True).size())


def main() -> None:
    print("=== 1. БАЗОВЫЙ ЗАМЕР (после первой сериализации, Parquet) ===")
    df_base = pd.read_parquet(BASELINE_PARQUET, engine="pyarrow")

    mem_base_bytes = int(df_base.memory_usage(deep=True).sum())
    mem_base_mb = round(mem_base_bytes / (1024**2), 2)

    print(f"Строк: {len(df_base)}, столбцов: {df_base.shape[1]}")
    print(f"Память (deep): {mem_base_mb} МБ")
    print("\n--- info(memory_usage='deep') ---")
    df_base.info(memory_usage="deep")

    # По каждому столбцу
    per_col_base = df_base.memory_usage(deep=True).to_frame("memory_bytes_base")
    per_col_base["memory_mb_base"] = (
        per_col_base["memory_bytes_base"] / (1024**2)
    ).round(3)

    # Доля уникальных значений для всех текстовых/строковых столбцов
    text_cols = [
        c
        for c in df_base.columns
        if pd.api.types.is_string_dtype(df_base[c])
        or str(df_base[c].dtype) in ("object", "string", "str")
    ]
    uniq_stats = {}
    print("\n--- Доля уникальных значений для текстовых столбцов ---")
    for c in text_cols:
        nunique = int(df_base[c].nunique(dropna=True))
        frac = round(nunique / len(df_base), 4) if len(df_base) else 0.0
        uniq_stats[c] = {"nunique": nunique, "unique_fraction": frac}
        print(f"  {c:45s}: nunique={nunique:7d}, доля={frac:.4f}")

    base_read_t = median_time(
        lambda: pd.read_parquet(BASELINE_PARQUET, engine="pyarrow")
    )
    base_group_t = group_time(df_base)
    base_size_mb = mb(BASELINE_PARQUET)

    print(f"\nЧтение baseline Parquet: {base_read_t:.4f} с (медиана 3 повторов)")
    print(f"Группировка baseline по '{config.GROUP_COL}': {base_group_t:.4f} с")

    # 2. Применение схемы и сохранение оптимизированного Parquet
    print("\n=== 2. ОПТИМИЗИРОВАННАЯ СХЕМА ===")
    df_opt = apply_schema(df_base)
    df_opt.to_parquet(
        OPTIMIZED_PARQUET, engine="pyarrow", compression="snappy", index=False
    )

    mem_opt_bytes = int(df_opt.memory_usage(deep=True).sum())
    mem_opt_mb = round(mem_opt_bytes / (1024**2), 2)
    opt_size_mb = mb(OPTIMIZED_PARQUET)

    print(f"Память после оптимизации (deep): {mem_opt_mb} МБ")
    print("\n--- info(memory_usage='deep') после оптимизации ---")
    df_opt.info(memory_usage="deep")

    opt_read_t = median_time(
        lambda: pd.read_parquet(OPTIMIZED_PARQUET, engine="pyarrow")
    )
    opt_group_t = group_time(df_opt)
    n_cat = int(sum(1 for t in df_opt.dtypes if str(t) == "category"))

    print(f"Чтение optimized Parquet: {opt_read_t:.4f} с")
    print(f"Группировка optimized по '{config.GROUP_COL}': {opt_group_t:.4f} с")
    print(f"Столбцов типа category: {n_cat}")

    # Сохраняем по-столбцовое сравнение памяти
    per_col_opt = df_opt.memory_usage(deep=True).to_frame("memory_bytes_opt")
    per_col_opt["memory_mb_opt"] = (per_col_opt["memory_bytes_opt"] / (1024**2)).round(
        3
    )
    per_col_comp = per_col_base.join(per_col_opt, how="outer")
    per_col_comp.to_csv(DOCS_DIR / "step10_memory_by_column.csv", encoding="utf-8")

    # Таблица 7
    def change(before: float, after: float) -> str:
        if before == 0:
            return "—"
        delta = (after - before) / before * 100
        return f"{delta:+.1f}%"

    table_md = f"""### Таблица 7. Результаты оптимизации схемы

| Показатель | До оптимизации | После | Изменение |
|---|---:|---:|---:|
| Объём файла на диске, МБ | {base_size_mb:.2f} | {opt_size_mb:.2f} | {change(base_size_mb, opt_size_mb)} |
| Объём в памяти, МБ | {mem_base_mb:.2f} | {mem_opt_mb:.2f} | {change(mem_base_mb, mem_opt_mb)} |
| Время чтения, с | {base_read_t:.4f} | {opt_read_t:.4f} | {change(base_read_t, opt_read_t)} |
| Время группировки, с | {base_group_t:.4f} | {opt_group_t:.4f} | {change(base_group_t, opt_group_t)} |
| Число столбцов типа category | 0 | {n_cat} | +{n_cat} |
"""
    print("\n" + table_md)
    (DOCS_DIR / "step10_table.md").write_text(table_md, encoding="utf-8")

    # JSON-сводка
    summary = {
        "rows": int(len(df_base)),
        "columns": int(df_base.shape[1]),
        "disk_mb": {"before": base_size_mb, "after": opt_size_mb},
        "memory_mb": {"before": mem_base_mb, "after": mem_opt_mb},
        "read_sec_median": {
            "before": round(base_read_t, 4),
            "after": round(opt_read_t, 4),
        },
        "group_sec_median": {
            "before": round(base_group_t, 4),
            "after": round(opt_group_t, 4),
        },
        "category_columns": n_cat,
        "text_unique_stats": uniq_stats,
    }
    (DOCS_DIR / "step10_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nСохранено: {DOCS_DIR / 'step10_table.md'}")
    print(f"Сохранено: {DOCS_DIR / 'step10_memory_by_column.csv'}")
    print(f"Сохранено: {DOCS_DIR / 'step10_summary.json'}")


if __name__ == "__main__":
    main()
