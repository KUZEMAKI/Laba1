from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from src import cleaning as C
from src import config

STAGES = {
    "normalize_columns": C.normalize_column_names,
    "coerce_types": C.coerce_types,
    "hidden_missing": C.handle_hidden_missing,
    "drop_duplicates": C.drop_duplicates,
    "normalize_categories": C.normalize_categories,
    "clean_text": C.clean_text_columns,
    "normalize_units": C.normalize_units,
    "domain_constraints": C.domain_constraints,
    "flag_outliers": C.flag_outliers,
}

# В каком порядке применять этапы
STAGE_ORDER = [
    "normalize_columns",
    "coerce_types",
    "hidden_missing",
    "drop_duplicates",
    "normalize_categories",
    "clean_text",
    "normalize_units",
    "domain_constraints",
    "flag_outliers",
]


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(sh)
    return logger


def load_input(path: Path, mode: str, logger: logging.Logger) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Входной файл не найден: {path}")

    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            df = pd.read_parquet(path, engine="pyarrow")
        elif suffix == ".csv":
            df = pd.read_csv(path, sep=";", low_memory=False)
        else:
            raise ValueError(f"Неподдерживаемый формат файла: {suffix}")
    except Exception as e:
        logger.error(f"Ошибка чтения файла {path}: {e}")
        raise

    if mode == "slice" and len(df) > 200_000:
        df = df.head(200_000)

    logger.info(f"Входной файл: {path}")
    logger.info(f"Режим: {mode} | строк: {len(df)}, столбцов: {df.shape[1]}")
    return df


def run_pipeline(args: argparse.Namespace) -> None:
    log_path = (
        Path(args.log)
        if args.log
        else config.PROJECT_ROOT / "docs" / "step13_pipeline.log"
    )
    logger = setup_logger(log_path)

    df = load_input(Path(args.input), args.mode, logger)
    log = C.CleaningLog()
    initial_rows = len(df)

    stages = args.stages.split(",") if args.stages else STAGE_ORDER

    for stage in stages:
        if stage not in STAGES:
            logger.warning(f"Неизвестный этап '{stage}' — пропущен")
            continue

        fn = STAGES[stage]
        before = len(df)
        logger.info(f"--- Этап: {stage} ---")

        if stage == "drop_duplicates":
            df, rem_full, rem_key = fn(df)
            entry = log.add(
                "drop_duplicates",
                before,
                len(df),
                removed=rem_full + rem_key,
                note=f"полных={rem_full}, по obs_id={rem_key}",
            )
        elif stage == "domain_constraints":
            df, changed = fn(df)
            entry = log.add("domain_constraints", before, len(df), changed=changed)
        elif stage == "flag_outliers":
            df, n_out = fn(df)
            entry = log.add("flag_outliers", before, len(df), note=f"выбросов={n_out}")
        else:
            df = fn(df)
            entry = log.add(stage, before, len(df))

        logger.info(json.dumps(entry, ensure_ascii=False))

    # Сохранение
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)
    logger.info(f"Результат сохранён: {out_path}")
    logger.info(f"Строк: {initial_rows} -> {len(df)}")

    # Журнал
    log_path_json = config.PROJECT_ROOT / "docs" / "step13_pipeline_log.json"
    log.to_json(log_path_json)
    logger.info(f"Журнал JSON: {log_path_json}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Пайплайн очистки данных GRQA")
    p.add_argument(
        "--input", required=True, help="Путь к исходному файлу (.parquet или .csv)"
    )
    p.add_argument("--output", required=True, help="Путь к результату (.parquet)")
    p.add_argument(
        "--mode",
        choices=["full", "slice"],
        default="slice",
        help="Режим: full — весь набор, slice — первые 200k строк",
    )
    p.add_argument(
        "--stages", default="", help="Список этапов через запятую (по умолчанию все)"
    )
    p.add_argument("--log", default="", help="Путь к файлу журнала (.log)")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        run_pipeline(args)
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
