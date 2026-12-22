"""ЛР3, часть 3: текстовые и табличные признаки, витрина features.parquet."""

from __future__ import annotations

import itertools
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config

TARGET_COL = "obs_value"
DATE_COL = "obs_date"
GROUP_COL = "site_country"

TEXT_COLS = [
    "site_name",
    "gemstat_meta_station_narrative",
]

TOKEN_RE = re.compile(r"[a-zа-я]+")
STOP_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "this",
    "that",
    "are",
    "was",
    "were",
    "has",
    "have",
    "not",
    "but",
    "its",
    "their",
    "into",
    "near",
    "based",
    "located",
    "river",
    "station",
    "sample",
    "point",
    "site",
    "вода",
    "для",
    "при",
    "или",
    "как",
    "что",
    "это",
    "на",
    "по",
    "от",
    "до",
    "не",
    "из",
    "за",
    "с",
    "в",
}

RE_CONCENTRATION = re.compile(
    r"\d+(?:[.,]\d+)?\s?(?:mg\s*/\s*l|mg\s*l-1|µg\s*/\s*l|ug\s*/\s*l|ppm)",
    re.IGNORECASE,
)
RE_WATER_OBJECT = re.compile(
    r"\b(?:river|stream|lake|lagoon|creek|canal|channel|basin|reservoir|estuary)\b",
    re.IGNORECASE,
)
RE_YEAR_OR_CODE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b|\b[a-z]{2,6}\d{2,6}\b|\b[a-f0-9]{16,}\b)",
    re.IGNORECASE,
)


def load_clean() -> pd.DataFrame:
    """Загружает очищенный набор из ЛР1."""
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, engine="pyarrow")


def build_text_series(df: pd.DataFrame) -> pd.Series:
    """Склеивает доступные текстовые столбцы в одну строку на запись."""
    cols = [c for c in TEXT_COLS if c in df.columns]
    if not cols:
        return pd.Series("", index=df.index, dtype="string")
    text = df[cols].astype("string").fillna("").agg(" ".join, axis=1)
    return text.str.strip()


def clean_text(text: str) -> str:
    """Нижний регистр, ё -> е, удаление разметки и пунктуации."""
    s = str(text).lower().replace("ё", "е")
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"[^a-zа-я0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize(text: str) -> list[str]:
    """Токенизация: слова длиной > 2 без стоп-слов."""
    words = TOKEN_RE.findall(clean_text(text))
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]


def extract_entities(text: str) -> dict:
    """Регулярные выражения: концентрации, водные объекты, годы/коды."""
    s = str(text)
    return {
        "has_concentration": bool(RE_CONCENTRATION.search(s)),
        "has_water_object": bool(RE_WATER_OBJECT.search(s)),
        "has_year_or_code": bool(RE_YEAR_OR_CODE.search(s)),
    }


def entities_summary(texts: pd.Series) -> pd.DataFrame:
    """Сводка по сущностям из регулярных выражений (число True/False)."""
    ent_df = pd.DataFrame(
        texts.map(extract_entities).tolist(),
        index=texts.index,
    )
    return ent_df.apply(lambda col: col.value_counts()).fillna(0).astype(int)


def freq_and_bigrams(texts, top_n: int = 30) -> dict:
    """Частотный словарь и топ биграмм."""
    words_counter: Counter = Counter()
    bigrams_counter: Counter = Counter()
    for text in texts:
        toks = tokenize(text)
        words_counter.update(toks)
        bigrams_counter.update(itertools.pairwise(toks))
    return {
        "top_words": words_counter.most_common(top_n),
        "top_bigrams": [
            (f"{a} {b}", c) for (a, b), c in bigrams_counter.most_common(top_n)
        ],
        "words_counter": words_counter,
        "bigrams_counter": bigrams_counter,
    }


def table_6(freq_res: dict, top_n: int = 5) -> pd.DataFrame:
    """Первые 5 строк: ранг, слово, частота, биграмма, частота."""
    words = freq_res["top_words"][:top_n]
    bigrams = freq_res["top_bigrams"][:top_n]
    rows = []
    for i in range(top_n):
        w, wc = words[i] if i < len(words) else ("", 0)
        b, bc = bigrams[i] if i < len(bigrams) else ("", 0)
        rows.append(
            {
                "Ранг": i + 1,
                "Слово": w,
                "Частота": wc,
                "Биграмма": b,
                "Частота биграммы": bc,
            }
        )
    return pd.DataFrame(rows)


def word_share_by_year(
    df: pd.DataFrame,
    texts: pd.Series,
    words: list[str],
    date_col: str = DATE_COL,
) -> pd.DataFrame:
    """Доля записей по годам, где встречается каждое из выбранных слов."""
    d = pd.DataFrame(
        {
            "text": texts,
            "date": pd.to_datetime(df[date_col], errors="coerce"),
        }
    )
    d = d.dropna(subset=["date"])
    d["year"] = d["date"].dt.year
    cleaned = d["text"].map(clean_text)

    out = {}
    for w in words:
        mask = cleaned.str.contains(rf"\b{re.escape(w)}\b", regex=True, na=False)
        out[w] = mask
    df_mask = pd.DataFrame(out)
    df_mask["year"] = d["year"].values
    shares = df_mask.groupby("year").mean()
    return shares


def tfidf_characteristic_words(
    df: pd.DataFrame,
    texts: pd.Series,
    group_col: str = GROUP_COL,
    groups: list[str] | None = None,
    top_n: int = 5,
) -> dict:
    """По 5 характерных слов для каждой группы через TF-IDF."""
    if groups is None:
        groups = df[group_col].value_counts().head(3).index.tolist()

    d = pd.DataFrame({"text": texts, "group": df[group_col].astype(str)})
    d = d[d["group"].isin(groups)].reset_index(drop=True)
    if d.empty:
        return {}

    vec = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        max_features=3000,
        min_df=2,
    )
    X = vec.fit_transform(d["text"].tolist())
    feature_names = np.array(vec.get_feature_names_out())

    res = {}
    for g in groups:
        idx = d.index[d["group"] == g].to_numpy()
        if len(idx) == 0:
            continue
        group_mean = np.asarray(X[idx].mean(axis=0)).ravel()
        rest_idx = d.index[d["group"] != g].to_numpy()
        rest_mean = (
            np.asarray(X[rest_idx].mean(axis=0)).ravel()
            if len(rest_idx) > 0
            else np.zeros_like(group_mean)
        )
        diff = group_mean - rest_mean
        top_idx = diff.argsort()[::-1][:top_n]
        res[g] = [(feature_names[i], float(diff[i])) for i in top_idx]
    return res


# ---------------------------------------------------------------------------
# Витрина признаков (features.parquet, FEATURES.md)
# ---------------------------------------------------------------------------


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Собирает витрину признаков (ключ + цель + признаки)."""
    out = pd.DataFrame(index=df.index)

    out["obs_id"] = df["obs_id"].astype("string")
    out["obs_value"] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    d = pd.to_datetime(df[DATE_COL], errors="coerce")
    out["year"] = d.dt.year.astype("float32")
    out["month"] = d.dt.month.astype("float32")
    out["day_of_week"] = d.dt.day_of_week.astype("float32")
    out["is_weekend"] = (d.dt.day_of_week >= 5).astype("float32")
    out["days_from_start"] = (d - d.min()).dt.days.astype("float32")
    out["quarter"] = d.dt.quarter.astype("float32")
    out["day_of_month"] = d.dt.day.astype("float32")

    if "obs_time" in df.columns:
        t = df["obs_time"].astype("string")
        out["obs_time_missing"] = (
            t.isna() | (t.str.strip() == "") | (t.str.lower() == "nan")
        ).astype("int8")
        hour = t.str.extract(r"^(\d{1,2}):")[0]
        out["hour"] = pd.to_numeric(hour, errors="coerce").astype("float32")

    for col in ["lat_wgs84", "lon_wgs84", "upstream_basin_area"]:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    if "upstream_basin_area" in df.columns:
        out["basin_area_missing"] = df["upstream_basin_area"].isna().astype("int8")

    for col in ["site_ts_availability", "site_ts_continuity"]:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    country = df[GROUP_COL].astype("string")
    out["site_country"] = country
    freq_country = country.value_counts(normalize=True)
    out["country_freq"] = country.map(freq_country).astype("float32")

    if "site_id" in df.columns:
        site = df["site_id"].astype("string")
        freq_site = site.value_counts(normalize=True)
        out["site_freq"] = site.map(freq_site).astype("float32")

    if "drainage_region_name" in df.columns:
        region = df["drainage_region_name"].astype("string")
        freq_region = region.value_counts(normalize=True)
        out["drainage_region_freq"] = region.map(freq_region).astype("float32")

    for name, value in [
        ("is_mexico", "mexico"),
        ("is_usa", "united states of america (the)"),
        ("is_canada", "canada"),
    ]:
        out[name] = (country == value).astype("float32")

    for cat_col in ["filtration", "detection_limit_flag", "param_form"]:
        if cat_col in df.columns:
            out[cat_col] = df[cat_col].astype("string")

    g = df.groupby(GROUP_COL, dropna=False)
    out["group_count"] = country.map(g.size()).astype("float32")

    if "lat_wgs84" in df.columns:
        med_lat = g["lat_wgs84"].transform("median")
        out["group_median_lat"] = med_lat.astype("float64")
        out["lat_minus_group_median"] = (
            pd.to_numeric(df["lat_wgs84"], errors="coerce") - med_lat
        ).astype("float64")

    if "lon_wgs84" in df.columns:
        med_lon = g["lon_wgs84"].transform("median")
        out["group_median_lon"] = med_lon.astype("float64")
        out["lon_minus_group_median"] = (
            pd.to_numeric(df["lon_wgs84"], errors="coerce") - med_lon
        ).astype("float64")

    texts = build_text_series(df)
    cleaned = texts.map(clean_text)
    out["text_len"] = texts.str.len().fillna(0).astype("int32")
    out["word_count"] = cleaned.str.split().str.len().fillna(0).astype("int32")

    ent = pd.DataFrame(texts.map(extract_entities).tolist(), index=texts.index)
    out["has_concentration"] = ent["has_concentration"].astype("int8")
    out["has_water_object"] = ent["has_water_object"].astype("int8")
    out["has_year_or_code"] = ent["has_year_or_code"].astype("int8")

    for w in ["water", "rio", "quality", "bridge", "usgs"]:
        out[f"has_{w}"] = cleaned.str.contains(
            rf"\b{w}\b", regex=True, na=False
        ).astype("int8")

    out["text_has_digit"] = texts.str.contains(r"\d", regex=True, na=False).astype(
        "int8"
    )
    out["text_has_paren"] = texts.str.contains(r"[()]", regex=True, na=False).astype(
        "int8"
    )

    return out


def select_features(
    table: pd.DataFrame,
    key_col: str = "obs_id",
    target_col: str = TARGET_COL,
    max_constant_share: float = 0.95,
    max_corr: float = 0.9,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Отбор: убрать почти постоянные (>95%) и пары с |corr| > 0.9."""
    feature_cols = [c for c in table.columns if c not in (key_col, target_col)]
    dropped: list[tuple[str, str]] = []
    kept: list[str] = []

    for c in feature_cols:
        vc = table[c].value_counts(dropna=False)
        top_share = float(vc.iloc[0]) / len(table) if len(vc) else 1.0
        if top_share >= max_constant_share or len(vc) <= 1:
            dropped.append((c, f"почти постоянный ({top_share:.1%})"))
        else:
            kept.append(c)

    numeric = table[kept].select_dtypes(include=[np.number])
    corr = numeric.corr().abs()

    pairs = []
    cols = list(numeric.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.loc[cols[i], cols[j]]
            if pd.notna(v) and v > max_corr:
                pairs.append((float(v), cols[i], cols[j]))
    pairs.sort(reverse=True)

    kept_set = set(kept)
    for v, a, b in pairs:
        if a in kept_set and b in kept_set:
            kept_set.discard(b)
            dropped.append((b, f"сильно коррелирует с {a} (|r|={v:.2f})"))

    selected_cols = [
        c for c in table.columns if c in (key_col, target_col) or c in kept_set
    ]
    return table[selected_cols].copy(), dropped


FEATURE_DESCRIPTIONS = {
    "obs_id": ("string", "идентификатор записи", "ключ, не признак", "нет"),
    "obs_value": ("float", "целевая переменная (DOC)", "цель", "цель"),
    "year": ("float32", "дата", "год obs_date", "да"),
    "month": ("float32", "дата", "месяц obs_date", "да"),
    "day_of_week": ("float32", "дата", "день недели obs_date", "да"),
    "is_weekend": ("float32", "дата", "флаг выходного", "да"),
    "days_from_start": ("float32", "дата", "дней от начала наблюдений", "да"),
    "quarter": ("float32", "дата", "квартал obs_date", "да"),
    "day_of_month": ("float32", "дата", "день месяца obs_date", "да"),
    "obs_time_missing": ("int8", "дата", "пропуск времени наблюдения", "да"),
    "hour": ("float32", "дата", "час из obs_time", "да"),
    "lat_wgs84": ("float64", "география", "широта", "да"),
    "lon_wgs84": ("float64", "география", "долгота", "да"),
    "upstream_basin_area": ("float64", "география", "площадь водосбора", "да"),
    "basin_area_missing": ("int8", "география", "пропуск площади водосбора", "да"),
    "site_ts_availability": (
        "float32",
        "агрегат группы",
        "доступность временного ряда створа",
        "да",
    ),
    "site_ts_continuity": (
        "float32",
        "агрегат группы",
        "непрерывность временного ряда створа",
        "да",
    ),
    "site_country": (
        "string",
        "категория",
        "страна (one-hot в Pipeline)",
        "да (one-hot)",
    ),
    "country_freq": ("float32", "категория", "доля записей страны", "да"),
    "site_freq": ("float32", "категория", "доля записей створа", "да"),
    "drainage_region_freq": ("float32", "категория", "доля записей бассейна", "да"),
    "is_mexico": ("float32", "категория", "флаг Мексики", "да"),
    "is_usa": ("float32", "категория", "флаг США", "да"),
    "is_canada": ("float32", "категория", "флаг Канады", "да"),
    "filtration": ("string", "категория", "признак фильтрации", "да (one-hot)"),
    "detection_limit_flag": (
        "string",
        "категория",
        "флаг предела обнаружения",
        "да (one-hot)",
    ),
    "param_form": ("string", "категория", "форма показателя", "да (one-hot)"),
    "group_count": ("float32", "агрегат группы", "число записей страны", "да"),
    "group_median_lat": ("float64", "агрегат группы", "медиана широты в стране", "да"),
    "lat_minus_group_median": (
        "float64",
        "агрегат группы",
        "отклонение широты от медианы страны",
        "да",
    ),
    "group_median_lon": ("float64", "агрегат группы", "медиана долготы в стране", "да"),
    "lon_minus_group_median": (
        "float64",
        "агрегат группы",
        "отклонение долготы от медианы страны",
        "да",
    ),
    "text_len": ("int32", "текст", "длина строки (символы)", "да"),
    "word_count": ("int32", "текст", "число слов", "да"),
    "has_concentration": ("int8", "текст", "найдена концентрация с единицами", "да"),
    "has_water_object": ("int8", "текст", "найден водный объект", "да"),
    "has_year_or_code": ("int8", "текст", "найден год/код", "да"),
    "has_water": ("int8", "текст", "есть слово water", "да"),
    "has_rio": ("int8", "текст", "есть слово rio", "да"),
    "has_quality": ("int8", "текст", "есть слово quality", "да"),
    "has_bridge": ("int8", "текст", "есть слово bridge", "да"),
    "has_usgs": ("int8", "текст", "есть слово usgs", "да"),
    "text_has_digit": ("int8", "текст", "есть цифры в тексте", "да"),
    "text_has_paren": ("int8", "текст", "есть скобки в тексте", "да"),
}


def write_features_md(
    selected: pd.DataFrame,
    dropped: list[tuple[str, str]],
    path: Path | None = None,
) -> Path:
    """Генерирует FEATURES.md по витрине и отброшенным столбцам."""
    if path is None:
        path = config.PROJECT_ROOT / "FEATURES.md"
    path = Path(path)

    feature_cols = [c for c in selected.columns if c not in ("obs_id", "obs_value")]
    lines = [
        "# Витрина признаков (features.parquet)",
        "",
        f"Ключ: `obs_id`. Цель: `obs_value`. Признаков после отбора: **{len(feature_cols)}**.",
        "",
        "| Колонка | Тип | Источник | Как получена | Модель |",
        "|---|---|---|---|---|",
    ]
    for c in selected.columns:
        dtype, source, how, use = FEATURE_DESCRIPTIONS.get(
            c, (str(selected[c].dtype), "—", "—", "—")
        )
        lines.append(f"| {c} | {dtype} | {source} | {how} | {use} |")

    lines += ["", "## Отброшенные столбцы", ""]
    if dropped:
        lines += ["| Колонка | Причина |", "|---|---|"]
        for c, reason in dropped:
            lines.append(f"| {c} | {reason} |")
    else:
        lines.append("Отброшенных столбцов нет.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def save_feature_table(df: pd.DataFrame) -> dict:
    """Собирает, отбирает, сохраняет features.parquet и FEATURES.md."""
    table = build_feature_table(df)
    selected, dropped = select_features(table)

    out_path = config.PROCESSED_DIR / "features.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected.to_parquet(out_path, engine="pyarrow", compression="snappy", index=False)

    md_path = write_features_md(selected, dropped)
    feature_cols = [c for c in selected.columns if c not in ("obs_id", "obs_value")]

    return {
        "features_path": str(out_path),
        "features_md": str(md_path),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "dropped": dropped,
        "shape": selected.shape,
    }


def _source_of(col: str) -> str:
    d = FEATURE_DESCRIPTIONS.get(col)
    return d[1] if d else "—"


def feature_composition(
    selected: pd.DataFrame,
    dropped: list[tuple[str, str]],
) -> pd.DataFrame:
    """Состав витрины по источникам (Таблица 7)."""
    selected_features = [
        c for c in selected.columns if c not in ("obs_id", "obs_value")
    ]
    source_groups = {
        "Категории": "категория",
        "Дата": "дата",
        "Агрегаты по группе": "агрегат группы",
        "Текст": "текст",
        "Исходные числовые": "география",
    }

    rows = []
    for label, src in source_groups.items():
        cols = [c for c in selected_features if _source_of(c) == src]
        examples = ", ".join(cols[:3]) if cols else "—"
        drop_cols = [c for c, _ in dropped if _source_of(c) == src]
        if drop_cols:
            drop_str = f"{len(drop_cols)}: {', '.join(drop_cols[:5])}"
            if len(drop_cols) > 5:
                drop_str += ", …"
        else:
            drop_str = "0"
        rows.append(
            {
                "Источник": label,
                "Колонок": len(cols),
                "Примеры": examples,
                "Отброшено при отборе": drop_str,
            }
        )

    rows.append(
        {
            "Источник": "Итого",
            "Колонок": len(selected_features),
            "Примеры": "—",
            "Отброшено при отборе": str(len(dropped)),
        }
    )
    return pd.DataFrame(rows)


def print_table_7(
    selected: pd.DataFrame,
    dropped: list[tuple[str, str]],
) -> pd.DataFrame:
    """Печатает Таблицу 7 в markdown."""
    t7 = feature_composition(selected, dropped)
    print("\n### Таблица 7. Состав витрины (признаков без ключа и цели)")
    print(t7.to_markdown(index=False))
    return t7


def main() -> None:
    """Команда python -m src.features: читает clean.parquet, пишет features.parquet и FEATURES.md."""
    df = load_clean()
    print("=== Витрина признаков (src.features) ===")
    print(f"Строк: {len(df)}, столбцов: {df.shape[1]}")

    res = save_feature_table(df)
    selected = pd.read_parquet(res["features_path"], engine="pyarrow")

    print(f"Форма витрины: {res['shape']}")
    print(f"Признаков (без obs_id и obs_value): {res['n_features']}")
    print(f"Файл: {res['features_path']}")
    print(f"Паспорт: {res['features_md']}")

    print("\nОтброшенные столбцы:")
    if res["dropped"]:
        for name, reason in res["dropped"]:
            print(f"  - {name}: {reason}")
    else:
        print("  (нет)")

    print_table_7(selected, res["dropped"])


if __name__ == "__main__":
    main()
