import gc
import json
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

# Входной файл: отладочный срез 200k строк (для полного файла замените на config.RAW_FILE)
CSV_INPUT = config.INTERIM_SLICE_FILE

PICKLE_FILE = config.INTERIM_DIR / "grqa_slice_200k.pkl"
FEATHER_FILE = config.INTERIM_DIR / "grqa_slice_200k.feather"
PARQUET_FILE = config.INTERIM_DIR / "grqa_slice_200k.parquet"

# Три столбца для проверки выборочного чтения из Parquet
COLS_3 = ["obs_id", "obs_date", "obs_value"]

N_REPEATS = 3
DOCS_DIR = config.PROJECT_ROOT / "docs"
CHART_PATH = DOCS_DIR / "step9_benchmark.png"
TABLE_PATH = DOCS_DIR / "step9_table.md"


def median_time(fn, repeats: int = N_REPEATS):
    """Выполняет fn repeats раз и возвращает (медиана, список всех времён)."""
    times = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - t0
        times.append(dt)
        del res
        gc.collect()
    return statistics.median(times), times


def mb(path: Path) -> float:
    return round(path.stat().st_size / (1024**2), 2)


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Входной файл: {CSV_INPUT} ({mb(CSV_INPUT)} МБ)")

    # 1. Чтение CSV (3 повтора, медиана)
    csv_read_med, csv_reads = median_time(
        lambda: pd.read_csv(CSV_INPUT, sep=";", low_memory=False)
    )
    # Один раз читаем для подготовки к сериализации
    df = pd.read_csv(CSV_INPUT, sep=";", low_memory=False)

    # Приводим object-столбцы к string, чтобы Arrow корректно писал Parquet/Feather
    df_prepared = df.copy()
    for col in df_prepared.select_dtypes(include=["object"]).columns:
        df_prepared[col] = df_prepared[col].astype("string")

    print(f"Строк: {len(df)}, столбцов: {df.shape[1]}")

    # 2. Pickle
    pickle_write_med, _ = median_time(lambda: df_prepared.to_pickle(PICKLE_FILE))
    pickle_read_med, _ = median_time(lambda: pd.read_pickle(PICKLE_FILE))

    # 3. Feather
    feather_write_med, _ = median_time(lambda: df_prepared.to_feather(FEATHER_FILE))
    feather_read_med, _ = median_time(lambda: pd.read_feather(FEATHER_FILE))

    # 4. Parquet (snappy)
    parquet_write_med, _ = median_time(
        lambda: df_prepared.to_parquet(
            PARQUET_FILE, engine="pyarrow", compression="snappy", index=False
        )
    )
    parquet_read_med, _ = median_time(
        lambda: pd.read_parquet(PARQUET_FILE, engine="pyarrow")
    )

    # 5. Parquet — только 3 столбца (только чтение)
    parquet_3cols_read_med, _ = median_time(
        lambda: pd.read_parquet(PARQUET_FILE, columns=COLS_3, engine="pyarrow")
    )

    csv_size_mb = mb(CSV_INPUT)
    pickle_size_mb = mb(PICKLE_FILE)
    feather_size_mb = mb(FEATHER_FILE)
    parquet_size_mb = mb(PARQUET_FILE)

    def ratio_read(t: float) -> float:
        return round(t / csv_read_med, 3) if csv_read_med else 0.0

    results = {
        "rows": len(df),
        "columns": int(df.shape[1]),
        "repeats": N_REPEATS,
        "time_sec_median": {
            "csv_read": round(csv_read_med, 4),
            "pickle_write": round(pickle_write_med, 4),
            "pickle_read": round(pickle_read_med, 4),
            "feather_write": round(feather_write_med, 4),
            "feather_read": round(feather_read_med, 4),
            "parquet_snappy_write": round(parquet_write_med, 4),
            "parquet_snappy_read": round(parquet_read_med, 4),
            "parquet_3cols_read": round(parquet_3cols_read_med, 4),
        },
        "raw_times_all_repeats": {
            "csv_read": [round(x, 4) for x in csv_reads],
        },
        "sizes_mb": {
            "csv": csv_size_mb,
            "pickle": pickle_size_mb,
            "feather": feather_size_mb,
            "parquet_snappy": parquet_size_mb,
        },
        "read_time_ratio_vs_csv": {
            "csv": 1.00,
            "pickle": ratio_read(pickle_read_med),
            "feather": ratio_read(feather_read_med),
            "parquet_snappy": ratio_read(parquet_read_med),
            "parquet_3cols": ratio_read(parquet_3cols_read_med),
        },
        "size_ratio_vs_csv": {
            "csv": 1.00,
            "pickle": round(pickle_size_mb / csv_size_mb, 2),
            "feather": round(feather_size_mb / csv_size_mb, 2),
            "parquet_snappy": round(parquet_size_mb / csv_size_mb, 2),
        },
    }

    print("\n=== JSON РЕЗУЛЬТАТЫ ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))

    # Формируем Markdown-таблицу (Таблица 6)
    table_md = f"""| Формат | Объём, МБ | Запись, с | Чтение, с | Отношение к CSV (время чтения) |
|---|---:|---:|---:|---:|
| CSV (исходный) | {csv_size_mb:.2f} | — | {csv_read_med:.4f} | 1,00 |
| Pickle | {pickle_size_mb:.2f} | {pickle_write_med:.4f} | {pickle_read_med:.4f} | {ratio_read(pickle_read_med):.2f} |
| Feather | {feather_size_mb:.2f} | {feather_write_med:.4f} | {feather_read_med:.4f} | {ratio_read(feather_read_med):.2f} |
| Parquet (snappy) | {parquet_size_mb:.2f} | {parquet_write_med:.4f} | {parquet_read_med:.4f} | {ratio_read(parquet_read_med):.2f} |
| Parquet, 3 столбца | {parquet_size_mb:.2f} (тот же файл) | - | {parquet_3cols_read_med:.4f} | {ratio_read(parquet_3cols_read_med):.2f} |
"""
    TABLE_PATH.write_text(table_md, encoding="utf-8")
    print("\n=== ТАБЛИЦА 6 ===")
    print(table_md)

    # Столбчатая диаграмма
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # График 1: объёмы файлов
    labels_size = ["CSV", "Pickle", "Feather", "Parquet\n(snappy)"]
    values_size = [csv_size_mb, pickle_size_mb, feather_size_mb, parquet_size_mb]
    axes[0].bar(
        labels_size, values_size, color=["#7f8c8d", "#e67e22", "#2ecc71", "#3498db"]
    )
    axes[0].set_title("Объём файлов (МБ)")
    axes[0].set_ylabel("МБ")
    for i, v in enumerate(values_size):
        axes[0].text(
            i, v + max(values_size) * 0.01, f"{v:.1f}", ha="center", fontsize=9
        )

    # График 2: медианное время чтения
    labels_read = [
        "CSV",
        "Pickle",
        "Feather",
        "Parquet\n(snappy)",
        "Parquet\n3 столбца",
    ]
    values_read = [
        csv_read_med,
        pickle_read_med,
        feather_read_med,
        parquet_read_med,
        parquet_3cols_read_med,
    ]
    axes[1].bar(
        labels_read,
        values_read,
        color=["#7f8c8d", "#e67e22", "#2ecc71", "#3498db", "#9b59b6"],
    )
    axes[1].set_title("Медианное время чтения (с)")
    axes[1].set_ylabel("секунды")
    for i, v in enumerate(values_read):
        axes[1].text(
            i, v + max(values_read) * 0.01, f"{v:.3f}", ha="center", fontsize=9
        )

    plt.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    print(f"\nДиаграмма сохранена: {CHART_PATH}")
    print(f"Таблица сохранена: {TABLE_PATH}")


if __name__ == "__main__":
    main()
