from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from src import config

TARGET_COL = "obs_value"
DATE_COL = "obs_date"
GROUP_COL = "site_country"
PERIOD = "M"  # месяц


def load_clean() -> pd.DataFrame:
    """Загружает очищенный набор из ЛР1."""
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, engine="pyarrow")
