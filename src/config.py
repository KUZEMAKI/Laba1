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
# Схема типов для GRQA DOC_GRQA (обоснована предметной областью)
OPTIMIZED_SCHEMA = {
    # Числовые (координаты, концентрации, площади, перцентили)
    "lat_wgs84": "float64",  # широта в градусах [-90, 90]
    "lon_wgs84": "float64",  # долгота в градусах [-180, 180]
    "upstream_basin_area": "float64",  # площадь водосбора >= 0, км²
    "obs_value": "float64",  # концентрация DOC >= 0, мг/л
    "source_obs_value": "float64",  # исходное значение концентрации
    "source_obs_percentile": "float32",  # перцентиль в [0, 100]
    "site_ts_availability": "float32",  # доля доступности ряда [0, 1]
    "site_ts_quality": "float32",  # метрика качества
    # Даты/время
    "obs_date": "datetime64",  # календарная дата
    # obs_time оставляем строковым/временем (много пропусков, разный формат)
    # Категориальные: ограниченный повторяющийся набор значений в предметной области
    "obs_time_zone": "category",
    "site_country": "category",
    "upstream_basin_area_unit": "category",
    "drainage_region_name": "category",
    "param_code": "category",
    "source_param_code": "category",
    "p_source_param_name": "category",
    "detection_limit_flag": "category",
    "param_form": "category",
    "source_param_form": "category",
    "unit": "category",
    "source_unit": "category",
    "filtration": "category",
    "obs_iqr_outlier": "category",
    "GLORICH_meta_Value_remark_code": "category",
    "WATERBASE_meta_procedureAnalysedMatrix": "category",
    "GEMSTAT_meta_Analysis_Method_Code": "category",
    "GEMSTAT_meta_Method_Name": "category",
    # Свободный текст / высококардинальные ID -> специализированный string
    "obs_id": "string",
    "site_id": "string",
    "site_name": "string",
    "obs_time": "string",
    "GEMSTAT_meta_Station_Narrative": "string",
    "GEMSTAT_meta_Parameter_Description": "string",
    "GEMSTAT_meta_Method_Description": "string",
    "GLORICH_meta_Value_remark_comment": "string",
    "GLORICH_meta_Meaning": "string",
    "WATERBASE_meta_Remarks": "string",
    "WQP_meta_ResultAnalyticalMethod_MethodName": "string",
    "WQP_meta_ResultLaboratoryCommentText": "string",
}

# Столбец для замера группировки
GROUP_COL = "site_country"
