import gc
import json
import platform
import statistics
import time
import tracemalloc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import psutil

from src import config

PARQUET = config.INTERIM_DIR / "grqa_slice_200k_optimized.parquet"
if not PARQUET.exists():
    PARQUET = config.INTERIM_DIR / "grqa_slice_200k.parquet"

DOCS_DIR = config.PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
CHART_PATH = DOCS_DIR / "step11_pandas_vs_polars.png"
TABLE_PATH = DOCS_DIR / "step11_table.md"
JSON_PATH = DOCS_DIR / "step11_summary.json"

N_REPEATS = 3
GROUP_COL = "site_country"
VALUE_COL = "obs_value"


def measure(fn, repeats: int = N_REPEATS):
    """Возвращает медианное время (с) и пик памяти (МБ) за repeats повторов."""
    times = []
    peaks_mb = []
    for _ in range(repeats):
        gc.collect()
        tracemalloc.start()
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(dt)
        peaks_mb.append(peak / (1024**2))
        del res
        gc.collect()
    return statistics.median(times), max(peaks_mb)


def main() -> None:
    # --- Конфигурация машины и версии ---
    vm = psutil.virtual_memory()
    env = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "pandas": pd.__version__,
        "polars": pl.__version__,
        "file": str(PARQUET),
    }
    print("=== КОНФИГУРАЦИЯ ===")
    print(json.dumps(env, ensure_ascii=False, indent=2))

    # --- Справочник стран (небольшой) ---
    countries = (
        pd.read_parquet(PARQUET, columns=[GROUP_COL], engine="pyarrow")[GROUP_COL]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    lookup_pd = pd.DataFrame(
        {
            GROUP_COL: countries,
            "region_iso": [f"REG_{i:03d}" for i in range(len(countries))],
        }
    )
    # Ключ справочника в polars — строка, чтобы совпадал с df_pl
    lookup_pl = pl.from_pandas(lookup_pd).with_columns(
        pl.col(GROUP_COL).cast(pl.String)
    )

    # --- Операции pandas ---
    def pd_read():
        return pd.read_parquet(PARQUET, engine="pyarrow")

    df_pd = pd_read()
    # Приводим ключ к строке, чтобы merge с lookup_pd работал без конфликтов типов
    df_pd[GROUP_COL] = df_pd[GROUP_COL].astype(str)

    def pd_filter():
        return df_pd[df_pd[VALUE_COL] > 0]

    def pd_group():
        return df_pd.groupby(GROUP_COL, observed=True)[VALUE_COL].median().reset_index()

    grp_pd = pd_group()

    def pd_sort():
        return grp_pd.sort_values(VALUE_COL, ascending=False)

    def pd_join():
        return df_pd.merge(lookup_pd, on=GROUP_COL, how="left")

    def pd_chain():
        return (
            df_pd[df_pd[VALUE_COL] > 0]
            .groupby(GROUP_COL, observed=True)[VALUE_COL]
            .median()
            .reset_index()
            .sort_values(VALUE_COL, ascending=False)
            .head(10)
        )

    # --- Операции polars (eager) ---
    def pl_read():
        return pl.read_parquet(PARQUET)

    df_pl = pl_read()
    # Приводим ключ к строке (cat -> str), чтобы join с lookup_pl работал
    df_pl = df_pl.with_columns(pl.col(GROUP_COL).cast(pl.String))

    def pl_filter():
        return df_pl.filter(pl.col(VALUE_COL) > 0)

    def pl_group_eager():
        return (
            df_pl.group_by(GROUP_COL)
            .agg(pl.col(VALUE_COL).median().alias("median_value"))
            .sort("median_value", descending=True)
        )

    grp_pl = pl_group_eager()

    def pl_sort():
        return grp_pl.sort("median_value", descending=False)

    def pl_join():
        return df_pl.join(lookup_pl, on=GROUP_COL, how="left")

    # --- Ленивый режим polars ---
    def pl_lazy_read():
        return pl.scan_parquet(PARQUET).collect()

    def pl_group_lazy():
        return (
            pl.scan_parquet(PARQUET)
            .filter(pl.col(VALUE_COL) > 0)
            .group_by(GROUP_COL)
            .agg(pl.col(VALUE_COL).median().alias("median_value"))
            .sort("median_value", descending=True)
            .collect()
        )

    def pl_chain_lazy():
        return (
            pl.scan_parquet(PARQUET)
            .filter(pl.col(VALUE_COL) > 0)
            .group_by(GROUP_COL)
            .agg(pl.col(VALUE_COL).median().alias("median_value"))
            .sort("median_value", descending=True)
            .head(10)
            .collect()
        )

    operations = [
        ("Чтение Parquet", pd_read, pl_read),
        ("Фильтрация", pd_filter, pl_filter),
        ("Группировка и агрегирование", pd_group, pl_group_eager),
        ("Сортировка", pd_sort, pl_sort),
        ("Соединение таблиц", pd_join, pl_join),
        ("Цепочка операций (ленивый режим)", pd_chain, pl_chain_lazy),
    ]

    rows = []
    print("\n=== ЗАМЕРЫ (медиана 3 повторов) ===")
    for name, fn_pd, fn_pl in operations:
        t_pd, mem_pd = measure(fn_pd)
        t_pl, mem_pl = measure(fn_pl)
        speedup = round(t_pd / t_pl, 2) if t_pl > 0 else None
        rows.append(
            {
                "operation": name,
                "pandas_sec": round(t_pd, 4),
                "polars_sec": round(t_pl, 4),
                "speedup": speedup,
                "pandas_peak_mb": round(mem_pd, 1),
                "polars_peak_mb": round(mem_pl, 1),
            }
        )
        print(
            f"{name:35s} | pandas={t_pd:.4f} c | polars={t_pl:.4f} c | "
            f"ускорение={speedup} | peak p={mem_pd:.1f} МБ, pl={mem_pl:.1f} МБ"
        )

    # Отдельный замер ленивой группировки polars (по заданию)
    t_lazy_group, mem_lazy_group = measure(pl_group_lazy)
    print(
        f"\nГруппировка polars (ленивый режим): {t_lazy_group:.4f} c, "
        f"peak={mem_lazy_group:.1f} МБ"
    )

    # --- Таблица 8 ---
    table_lines = [
        "### Таблица 8. Сравнение производительности pandas и polars",
        "",
        "| Операция | pandas, с | polars, с | Ускорение |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        table_lines.append(
            f"| {r['operation']} | {r['pandas_sec']:.4f} | "
            f"{r['polars_sec']:.4f} | {r['speedup']} |"
        )
    table_md = "\n".join(table_lines) + "\n"
    TABLE_PATH.write_text(table_md, encoding="utf-8")
    print("\n" + table_md)

    # --- Диаграмма ---
    labels = [r["operation"].replace(" (ленивый режим)", "\n(ленивый)") for r in rows]
    pd_vals = [r["pandas_sec"] for r in rows]
    pl_vals = [r["polars_sec"] for r in rows]

    x = range(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(
        [i - width / 2 for i in x],
        pd_vals,
        width,
        label="pandas",
        color="#3498db",
    )
    ax.bar(
        [i + width / 2 for i in x],
        pl_vals,
        width,
        label="polars",
        color="#e67e22",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Время, с (медиана)")
    ax.set_title("Сравнение производительности pandas и polars (200k строк)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    plt.close()
    print(f"Диаграмма сохранена: {CHART_PATH}")

    summary = {
        "environment": env,
        "results": rows,
        "polars_lazy_group_sec": round(t_lazy_group, 4),
        "polars_lazy_group_peak_mb": round(mem_lazy_group, 1),
    }
    JSON_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Сводка сохранена: {JSON_PATH}")


if __name__ == "__main__":
    main()
