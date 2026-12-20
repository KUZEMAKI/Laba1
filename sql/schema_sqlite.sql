-- countries определение

CREATE TABLE countries (
    country_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    site_country TEXT NOT NULL UNIQUE
);


-- parameters определение

CREATE TABLE parameters (
    param_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    param_code TEXT,
    param_form TEXT,
    source_param_code TEXT,
    UNIQUE (param_code, param_form, source_param_code)
);


-- sites определение

CREATE TABLE sites (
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


-- units определение

CREATE TABLE units (
    unit_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    unit TEXT NOT NULL UNIQUE
);


-- observations определение

CREATE TABLE observations (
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
    site_ts_quality REAL,
    is_outlier INTEGER DEFAULT 0,
    FOREIGN KEY (site_fk) REFERENCES sites(site_pk),
    FOREIGN KEY (country_fk) REFERENCES countries(country_pk),
    FOREIGN KEY (unit_fk) REFERENCES units(unit_pk),
    FOREIGN KEY (param_fk) REFERENCES parameters(param_pk)
);