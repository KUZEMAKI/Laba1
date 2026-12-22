# Витрина признаков (features.parquet)

Ключ: `obs_id`. Цель: `obs_value`. Признаков после отбора: **27**.

| Колонка | Тип | Источник | Как получена | Модель |
|---|---|---|---|---|
| obs_id | string | идентификатор записи | ключ, не признак | нет |
| obs_value | float | целевая переменная (DOC) | цель | цель |
| year | float32 | дата | год obs_date | да |
| month | float32 | дата | месяц obs_date | да |
| day_of_week | float32 | дата | день недели obs_date | да |
| day_of_month | float32 | дата | день месяца obs_date | да |
| hour | float32 | дата | час из obs_time | да |
| lat_wgs84 | float64 | география | широта | да |
| lon_wgs84 | float64 | география | долгота | да |
| upstream_basin_area | float64 | география | площадь водосбора | да |
| basin_area_missing | int8 | география | пропуск площади водосбора | да |
| site_ts_availability | float32 | агрегат группы | доступность временного ряда створа | да |
| site_ts_continuity | float32 | агрегат группы | непрерывность временного ряда створа | да |
| site_country | string | категория | страна (one-hot в Pipeline) | да (one-hot) |
| country_freq | float32 | категория | доля записей страны | да |
| site_freq | float32 | категория | доля записей створа | да |
| drainage_region_freq | float32 | категория | доля записей бассейна | да |
| is_usa | float32 | категория | флаг США | да |
| is_canada | float32 | категория | флаг Канады | да |
| lat_minus_group_median | float64 | агрегат группы | отклонение широты от медианы страны | да |
| lon_minus_group_median | float64 | агрегат группы | отклонение долготы от медианы страны | да |
| text_len | int32 | текст | длина строки (символы) | да |
| has_water_object | int8 | текст | найден водный объект | да |
| has_year_or_code | int8 | текст | найден год/код | да |
| has_rio | int8 | текст | есть слово rio | да |
| has_bridge | int8 | текст | есть слово bridge | да |
| has_usgs | int8 | текст | есть слово usgs | да |
| text_has_digit | int8 | текст | есть цифры в тексте | да |
| text_has_paren | int8 | текст | есть скобки в тексте | да |

## Отброшенные столбцы

| Колонка | Причина |
|---|---|
| is_weekend | почти постоянный (95.8%) |
| obs_time_missing | почти постоянный (100.0%) |
| filtration | почти постоянный (100.0%) |
| detection_limit_flag | почти постоянный (96.9%) |
| param_form | почти постоянный (100.0%) |
| has_concentration | почти постоянный (100.0%) |
| has_water | почти постоянный (95.3%) |
| has_quality | почти постоянный (96.0%) |
| group_count | сильно коррелирует с country_freq (|r|=1.00) |
| days_from_start | сильно коррелирует с year (|r|=1.00) |
| word_count | сильно коррелирует с text_len (|r|=1.00) |
| group_median_lon | сильно коррелирует с lon_wgs84 (|r|=0.98) |
| group_median_lat | сильно коррелирует с lat_wgs84 (|r|=0.98) |
| quarter | сильно коррелирует с month (|r|=0.97) |
| is_mexico | сильно коррелирует с country_freq (|r|=0.94) |
