from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RAW_FILE = RAW_DIR / "GRQA_data" / "DOC_GRQA.csv"
INTERIM_SLICE_FILE = INTERIM_DIR / "grqa_slice_200k.csv"
SLICE_ROWS = 200_000

# Разделитель в GRQA CSV
DELIMITER = ";"
ENCODING = "utf-8"
