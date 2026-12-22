"""ЛР3, часть 3: текстовые и табличные признаки, витрина features.parquet."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config

TARGET_COL = "obs_value"
DATE_COL = "obs_date"
GROUP_COL = "site_country"

# текстовые столбцы GRQA (имена после очистки ЛР1 — в нижнем регистре)
TEXT_COLS = [
    "site_name",
    "gemstat_meta_station_narrative",
]

PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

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

# Регулярные выражения предметной области (водный мониторинг DOC)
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


def freq_and_bigrams(texts, top_n: int = 30) -> dict:
    """Частотный словарь и топ биграмм."""
    words_counter: Counter = Counter()
    bigrams_counter: Counter = Counter()
    for text in texts:
        toks = tokenize(text)
        words_counter.update(toks)
        bigrams_counter.update(zip(toks, toks[1:]))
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
        {"text": texts, "date": pd.to_datetime(df[date_col], errors="coerce")}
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


def entities_summary(texts: pd.Series) -> pd.DataFrame:
    """Сводка по сущностям из регулярных выражений (число True/False)."""
    ent_df = pd.DataFrame(
        texts.map(extract_entities).tolist(),
        index=texts.index,
    )
    return ent_df.apply(lambda col: col.value_counts()).fillna(0).astype(int)
