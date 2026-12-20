from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config

DOCS_DIR = config.PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = config.INTERIM_SLICE_FILE
PICKLE_FILE = config.INTERIM_DIR / "grqa_slice_200k.pkl"
FEATHER_FILE = config.INTERIM_DIR / "grqa_slice_200k.feather"
PARQUET_FILE = config.INTERIM_DIR / "grqa_slice_200k.parquet"

CHART_SIZE_PATH = DOCS_DIR / "step9_size_chart.png"


def size_mb(path: Path) -> float:
    return round(path.stat().st_size / (1024**2), 2)


def main() -> None:
    formats = ["CSV", "Pickle", "Feather", "Parquet"]
    sizes = [
        size_mb(CSV_FILE),
        size_mb(PICKLE_FILE),
        size_mb(FEATHER_FILE),
        size_mb(PARQUET_FILE),
    ]
    colors = ["gray", "blue", "green", "orange"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(formats, sizes, color=colors)

    plt.title("Сравнение размера файлов по форматам")
    plt.xlabel("Формат")
    plt.ylabel("Размер, МБ")

    for bar, val in zip(bars, sizes):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(sizes) * 0.01,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(CHART_SIZE_PATH, dpi=150)
    plt.close()

    print("Размеры (МБ):")
    for f, s in zip(formats, sizes):
        print(f"  {f}: {s}")
    print(f"Диаграмма сохранена: {CHART_SIZE_PATH}")


if __name__ == "__main__":
    main()
