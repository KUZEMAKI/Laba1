from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd

from src import config

DB_PATH = config.PROCESSED_DIR / "laba1_sqlite.db"
CLEAN_PARQUET = config.PROCESSED_DIR / "clean.parquet"
BATCH_SIZE = 10_000


def get_or_create_lookup(
    conn: sqlite3.Connection,
    table: str,
    key_col: str,
    pk_col: str,
    values: pd.Series,
) -> dict:
    """Возвращает словарь значение -> pk; при отсутствии вставляет."""
    cur = conn.cursor()
    uniq = values.dropna().astype(str).unique().tolist()
    cur.executemany(
        f"INSERT OR IGNORE INTO {table} ({key_col}) VALUES (?)",
        [(v,) for v in uniq],
    )
    conn.commit()
    cur.execute(f"SELECT {key_col}, {pk_col} FROM {table}")
    return {str(k): pk for k, pk in cur.fetchall()}


def main() -> None:
    print("=== Загрузка clean.parquet в SQLite ===")
    df = pd.read_parquet(CLEAN_PARQUET, engine="pyarrow")
    print(f"Строк: {len(df)}, столбцов: {df.shape[1]}")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON;")
    cur = conn.cursor()

    # Создание таблиц, если их ещё нет
    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS countries (
            country_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            site_country TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS units (
            unit_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            unit TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS parameters (
            param_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            param_code TEXT,
            param_form TEXT,
            source_param_code TEXT,
            UNIQUE (param_code, param_form, source_param_code)
        );
        CREATE TABLE IF NOT EXISTS sites (
            site_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            site_id TEXT,
            site_name TEXT,
            lat_wgs84 REAL,
            lon_wgs84 REAL,
            upstream_basin_area REAL,
            upstream_basin_area_unit TEXT,
            drainage_region_name TEXT,
            UNIQUE (site_id, site_name)
        );
        CREATE TABLE IF NOT EXISTS observations (
            obs_pk INTEGER PRIMARY KEY AUTOINCREMENT,
            obs_id TEXT UNIQUE,
            obs_date TEXT,
            obs_time TEXT,
            obs_time_zone TEXT,
            site_fk INTEGER,
            country_fk INTEGER,
            unit_fk INTEGER,
            param_fk INTEGER,
            obs_value REAL,
            source_obs_value REAL,
            detection_limit_flag TEXT,
            filtration TEXT,
            source_obs_percentile REAL,
            obs_iqr_outlier TEXT,
            site_ts_availability REAL,
            site_ts_continuity REAL,
            is_outlier INTEGER DEFAULT 0,
            FOREIGN KEY (site_fk) REFERENCES sites(site_pk),
            FOREIGN KEY (country_fk) REFERENCES countries(country_pk),
            FOREIGN KEY (unit_fk) REFERENCES units(unit_pk),
            FOREIGN KEY (param_fk) REFERENCES parameters(param_pk)
        );
        """
    )

    # Справочники
    countries_map = get_or_create_lookup(
        conn, "countries", "site_country", "country_pk", df["site_country"]
    )
    units_map = get_or_create_lookup(conn, "units", "unit", "unit_pk", df["unit"])
    print(f"Справочник countries: {len(countries_map)}, units: {len(units_map)}")

    # parameters — составной ключ
    params_df = (
        df[["param_code", "param_form", "source_param_code"]]
        .drop_duplicates()
        .astype(str)
        .reset_index(drop=True)
    )
    cur.executemany(
        "INSERT OR IGNORE INTO parameters (param_code, param_form, source_param_code) "
        "VALUES (?, ?, ?)",
        params_df[["param_code", "param_form", "source_param_code"]].itertuples(
            index=False, name=None
        ),
    )
    conn.commit()
    cur.execute(
        "SELECT param_code, param_form, source_param_code, param_pk FROM parameters"
    )
    param_map = {(r[0], r[1], r[2]): r[3] for r in cur.fetchall()}
    print(f"Справочник parameters: {len(param_map)}")

    # sites — уникальные по (site_id, site_name)
    sites_df = (
        df[
            [
                "site_id",
                "site_name",
                "lat_wgs84",
                "lon_wgs84",
                "upstream_basin_area",
                "upstream_basin_area_unit",
                "drainage_region_name",
            ]
        ]
        .drop_duplicates(subset=["site_id", "site_name"])
        .reset_index(drop=True)
    )
    cur.executemany(
        """INSERT OR IGNORE INTO sites
           (site_id, site_name, lat_wgs84, lon_wgs84, upstream_basin_area,
            upstream_basin_area_unit, drainage_region_name)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        sites_df.itertuples(index=False, name=None),
    )
    conn.commit()
    cur.execute("SELECT site_id, site_name, site_pk FROM sites")
    site_map = {(r[0], r[1]): r[2] for r in cur.fetchall()}
    print(f"Справочник sites: {len(site_map)}")

    # Внешние ключи
    df["country_fk"] = df["site_country"].astype(str).map(countries_map)
    df["unit_fk"] = df["unit"].astype(str).map(units_map)
    df["param_fk"] = [
        param_map.get((str(a), str(b), str(c)))
        for a, b, c in zip(df["param_code"], df["param_form"], df["source_param_code"])
    ]
    df["site_fk"] = [
        site_map.get((a, b)) for a, b in zip(df["site_id"], df["site_name"])
    ]

    # Приводим datetime-столбцы к строке: sqlite3 не принимает pandas Timestamp
    for col in df.select_dtypes(
        include=["datetime64[ns]", "datetime64[us]", "datetime64"]
    ).columns:
        df[col] = df[col].dt.strftime("%Y-%m-%d %H:%M:%S")

    # Реальные столбцы clean.parquet, которые пишем в observations
    available_cols = [
        "obs_id",
        "obs_date",
        "obs_time",
        "obs_time_zone",
        "site_fk",
        "country_fk",
        "unit_fk",
        "param_fk",
        "obs_value",
        "source_obs_value",
        "detection_limit_flag",
        "filtration",
        "source_obs_percentile",
        "obs_iqr_outlier",
        "site_ts_availability",
        "site_ts_continuity",
        "is_outlier",
    ]

    # Если каких-то столбцов нет — добавим как None (NULL), чтобы INSERT не падал
    for c in available_cols:
        if c not in df.columns:
            df[c] = None

    df["is_outlier"] = (
        pd.to_numeric(df["is_outlier"], errors="coerce").fillna(0).astype(int)
    )

    placeholders = ",".join(["?"] * len(available_cols))
    sql = (
        f"INSERT OR IGNORE INTO observations ({','.join(available_cols)}) "
        f"VALUES ({placeholders})"
    )

    t0 = time.perf_counter()
    total = 0
    for start in range(0, len(df), BATCH_SIZE):
        batch = df.iloc[start : start + BATCH_SIZE][available_cols]
        cur.executemany(sql, batch.itertuples(index=False, name=None))
        conn.commit()
        total += len(batch)
    elapsed = time.perf_counter() - t0
    print(f"Загружено наблюдений: {total}, время: {elapsed:.2f} с (batch={BATCH_SIZE})")
    conn.close()


if __name__ == "__main__":
    main()
