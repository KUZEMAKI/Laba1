"""ЛР3, часть 5: модели (регрессия, классификация, baseline, переобучение, важность)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src import config

TARGET_REG = "obs_value"
TARGET_CLF = "is_outlier"
KEY_COL = "obs_id"

SAMPLE_SIZE = 50_000
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

OVERFIT_DEPTHS = [1, 2, 4, 8, 16, None]

MODELS_DIR = config.PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_NOTES = {
    "lat_wgs84": "Часть 1/2: широта различает страны/кластеры (кластер 3 — северные станции +3.94); ЛР2: медианы по странам различаются.",
    "lon_wgs84": "Часть 1/2: долгота различает страны/кластеры (кластер 1 — восточные +1.02, кластер 0 — западные −0.75).",
    "upstream_basin_area": "Часть 3: площадь водосбора; в кластере 3 пропуски (basin_area_missing) отличают северные станции.",
    "country_freq": "Часть 1/2: страна — значимый фактор (Краскел-Уоллис p<0.001); частотное кодирование в Части 3.",
    "site_country": "Часть 1/2: тесты Манна-Уитни/Краскела-Уоллиса показали различия между странами; в кластерах страны почти разделились.",
    "site_ts_availability": "Часть 3: агрегат по группе — доступность временного ряда створа.",
    "site_ts_continuity": "Часть 3: агрегат по группе — непрерывность временного ряда створа; отличает кластеры 1 и 2.",
    "text_len": "Часть 3 (текст): длина описания; кластер 5 — подробные описания (+5.93).",
    "word_count": "Часть 3 (текст): число слов; сильно коррелирует с text_len (|r|=1.00) и отброшен.",
    "has_water_object": "Часть 3 (текст): регулярное выражение water object; кластер 0 — Канада (+1.20).",
    "has_year_or_code": "Часть 3 (текст): наличие года/кода; кластеры 4 и 5 (+2.45 / +3.05).",
    "has_usgs": "Часть 3 (текст): слово usgs; кластер 4 — станции USGS (+3.71).",
    "year": "Часть 2: ряд по датам, перелом 2012-11; год — временной признак.",
    "month": "Часть 2: сезонность (period=12), месяц — признак.",
    "day_of_week": "Часть 3: дата; слабо различает.",
    "is_weekend": "Часть 3: почти постоянный (95.8%), отброшен.",
    "drainage_region_freq": "Часть 3: категория бассейна; частотное кодирование.",
    "is_mexico": "Часть 1/2: Мексика — крупнейшая группа (69 421); сильно коррелирует с country_freq.",
}


def load_features() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Выполните: poetry run python -m src.features"
        )
    return pd.read_parquet(path, engine="pyarrow")


def load_outlier_target() -> pd.DataFrame:
    path = config.PROCESSED_DIR / "clean.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Не найден {path}. Выполните ЛР1.")
    return pd.read_parquet(path, columns=[KEY_COL, TARGET_CLF], engine="pyarrow")


def build_dataset() -> tuple[
    pd.DataFrame, pd.Series, pd.Series, list[str], list[str], list[str]
]:
    features = load_features()
    outlier = load_outlier_target()
    df = features.merge(outlier, on=KEY_COL, how="left")

    feature_cols = [c for c in features.columns if c not in (KEY_COL, TARGET_REG)]
    cat_cols = (
        df[feature_cols]
        .select_dtypes(include=["object", "string", "category"])
        .columns.tolist()
    )
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X = df[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype("object").where(X[c].notna(), "missing")
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    y_reg = pd.to_numeric(df[TARGET_REG], errors="coerce")
    y_clf = pd.to_numeric(df[TARGET_CLF], errors="coerce").fillna(0).astype(int)

    valid = y_reg.notna() & y_clf.notna()
    X = X.loc[valid].reset_index(drop=True)
    y_reg = y_reg.loc[valid].reset_index(drop=True)
    y_clf = y_clf.loc[valid].reset_index(drop=True)

    return X, y_reg, y_clf, feature_cols, num_cols, cat_cols


def sample_dataset(
    X: pd.DataFrame,
    y_reg: pd.Series,
    y_clf: pd.Series,
    n: int = SAMPLE_SIZE,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    if len(X) <= n:
        return X, y_reg, y_clf
    idx = X.sample(n=n, random_state=RANDOM_STATE).index
    return (
        X.loc[idx].reset_index(drop=True),
        y_reg.loc[idx].reset_index(drop=True),
        y_clf.loc[idx].reset_index(drop=True),
    )


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def make_reg_models(num_cols: list[str], cat_cols: list[str]) -> dict[str, Pipeline]:
    return {
        "Baseline": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                ("model", DummyRegressor(strategy="median")),
            ]
        ),
        "Линейная": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
            ]
        ),
        "Деревья": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=50,
                        max_depth=12,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def make_clf_models(num_cols: list[str], cat_cols: list[str]) -> dict[str, Pipeline]:
    return {
        "Baseline": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Линейная": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                (
                    "model",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "Деревья": Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=50,
                        max_depth=12,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate_regression(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    preds = {}
    for name, model in models.items():
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        )
        mae_cv = -scores
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        preds[name] = pred
        mae_test = mean_absolute_error(y_test, pred)
        rows.append(
            {
                "Задача": "Регрессия",
                "Модель": name,
                "CV": f"{mae_cv.mean():.4f} ± {mae_cv.std():.4f}",
                "Тест": f"{mae_test:.4f}",
            }
        )
    return pd.DataFrame(rows), preds


def evaluate_classification(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    preds = {}
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=1
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        preds[name] = pred
        f1 = f1_score(y_test, pred, average="macro", zero_division=0)
        rows.append(
            {
                "Задача": "Классификация",
                "Модель": name,
                "CV": f"{scores.mean():.4f} ± {scores.std():.4f}",
                "Тест": f"{f1:.4f}",
            }
        )
    return pd.DataFrame(rows), preds


def extra_regression_metrics(
    y_test: pd.Series, preds: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for name, pred in preds.items():
        rows.append(
            {
                "Модель": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
                "R2": r2_score(y_test, pred),
            }
        )
    return pd.DataFrame(rows)


def extra_classification_metrics(
    y_test: pd.Series, preds: dict[str, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for name, pred in preds.items():
        rows.append(
            {
                "Модель": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision macro": precision_score(
                    y_test, pred, average="macro", zero_division=0
                ),
                "Recall macro": recall_score(
                    y_test, pred, average="macro", zero_division=0
                ),
                "F1 macro": f1_score(y_test, pred, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(cm: np.ndarray, out_path: str | Path | None = None) -> Path:
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_10_confusion_matrix.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred 0", "pred 1"])
    ax.set_yticklabels(["true 0", "true 1"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    ax.set_title("Матрица ошибок (Деревья, классификация)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_model(model: Pipeline, name: str) -> Path:
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, path)
    return path


def print_table_10(df_reg: pd.DataFrame, df_clf: pd.DataFrame) -> pd.DataFrame:
    t10 = pd.concat([df_reg, df_clf], ignore_index=True)
    t10 = t10.rename(columns={"CV": "Кросс-валидация, среднее ± разброс"})
    print("\n### Таблица 10. Сравнение моделей")
    print(t10.to_markdown(index=False))
    return t10


def permutation_top(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scoring: str,
    feature_cols: list[str],
    top_n: int = 10,
    n_repeats: int = 5,
) -> pd.DataFrame:
    """Перестановочная важность признаков (топ-n)."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "importance": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return imp.head(top_n)


def save_importance_json(
    reg_imp: pd.DataFrame,
    clf_imp: pd.DataFrame,
    path: Path | None = None,
) -> Path:
    if path is None:
        path = MODELS_DIR / "importance.json"
    payload = {
        "regression": [
            {
                "rank": i + 1,
                "feature": str(r.feature),
                "importance": float(r.importance),
            }
            for i, r in reg_imp.reset_index(drop=True).iterrows()
        ],
        "classification": [
            {
                "rank": i + 1,
                "feature": str(r.feature),
                "importance": float(r.importance),
            }
            for i, r in clf_imp.reset_index(drop=True).iterrows()
        ],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def print_table_12(
    reg_imp: pd.DataFrame,
    clf_imp: pd.DataFrame,
    top_n: int = 5,
    which: str = "regression",
) -> pd.DataFrame:
    imp = reg_imp if which == "regression" else clf_imp
    rows = []
    for i, r in imp.head(top_n).reset_index(drop=True).iterrows():
        feat = str(r["feature"])
        rows.append(
            {
                "Ранг": i + 1,
                "Признак": feat,
                "Важность": round(float(r["importance"]), 5),
                "Что говорили часть 1 и часть 3": FEATURE_NOTES.get(feat, "—"),
            }
        )
    t12 = pd.DataFrame(rows)
    print(f"\n### Таблица 12. Важность признаков ({which}, топ-5)")
    print(t12.to_markdown(index=False))
    return t12


def run_models() -> dict:
    X, y_reg, y_clf, feature_cols, num_cols, cat_cols = build_dataset()
    print(
        f"Данные: {X.shape}, признаков: {len(feature_cols)} "
        f"(числовых {len(num_cols)}, категориальных {len(cat_cols)})"
    )

    X, y_reg, y_clf = sample_dataset(X, y_reg, y_clf)
    print(f"Выборка для моделей: {X.shape}")

    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    reg_models = make_reg_models(num_cols, cat_cols)
    df_reg, preds_reg = evaluate_regression(
        reg_models, X_train_r, y_train_r, X_test_r, y_test_r
    )
    extra_reg = extra_regression_metrics(y_test_r, preds_reg)

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X,
        y_clf,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_clf,
    )
    clf_models = make_clf_models(num_cols, cat_cols)
    df_clf, preds_clf = evaluate_classification(
        clf_models, X_train_c, y_train_c, X_test_c, y_test_c
    )
    extra_clf = extra_classification_metrics(y_test_c, preds_clf)

    t10 = print_table_10(df_reg, df_clf)

    print("\n### Доп. метрики регрессии")
    print(extra_reg.round(4).to_markdown(index=False))
    print("\n### Доп. метрики классификации")
    print(extra_clf.round(4).to_markdown(index=False))

    cm = confusion_matrix(y_test_c, preds_clf["Деревья"])
    print("\n### Матрица ошибок (классификация, Деревья)")
    print(
        pd.DataFrame(
            cm,
            index=["true_0", "true_1"],
            columns=["pred_0", "pred_1"],
        ).to_markdown()
    )
    cm_path = plot_confusion_matrix(cm)
    print(f"Матрица ошибок сохранена: {cm_path}")

    best_reg_name = df_reg.loc[df_reg["Тест"].astype(float).idxmin(), "Модель"]
    best_clf_name = df_clf.loc[df_clf["Тест"].astype(float).idxmax(), "Модель"]
    print(
        f"\nЛучшая модель регрессии: {best_reg_name}; "
        f"лучшая модель классификации: {best_clf_name}"
    )

    best_reg_model = reg_models[best_reg_name]
    best_clf_model = clf_models[best_clf_name]

    reg_path = save_model(best_reg_model, "regressor")
    clf_path = save_model(best_clf_model, "classifier")
    print(f"Сохранено: {reg_path}")
    print(f"Сохранено: {clf_path}")

    print("\n=== Перестановочная важность (топ-10) ===")
    reg_imp = permutation_top(
        best_reg_model,
        X_test_r,
        y_test_r,
        scoring="neg_mean_absolute_error",
        feature_cols=feature_cols,
        top_n=10,
    )
    clf_imp = permutation_top(
        best_clf_model,
        X_test_c,
        y_test_c,
        scoring="f1_macro",
        feature_cols=feature_cols,
        top_n=10,
    )
    print("\nРегрессия:")
    print(reg_imp.round(5).to_markdown(index=False))
    print("\nКлассификация:")
    print(clf_imp.round(5).to_markdown(index=False))

    imp_path = save_importance_json(reg_imp, clf_imp)
    print(f"\nСохранено: {imp_path}")

    t12_reg = print_table_12(reg_imp, clf_imp, top_n=5, which="regression")
    t12_clf = print_table_12(reg_imp, clf_imp, top_n=5, which="classification")

    return {
        "table_10": t10,
        "df_reg": df_reg,
        "df_clf": df_clf,
        "extra_reg": extra_reg,
        "extra_clf": extra_clf,
        "confusion_matrix": cm,
        "cm_path": str(cm_path),
        "best_reg": best_reg_name,
        "best_clf": best_clf_name,
        "regressor_path": str(reg_path),
        "classifier_path": str(clf_path),
        "reg_imp": reg_imp,
        "clf_imp": clf_imp,
        "importance_path": str(imp_path),
        "table_12_reg": t12_reg,
        "table_12_clf": t12_clf,
    }


# ---------------------------------------------------------------------------
# Шаг 12. Переобучение дерева решений и утечка
# ---------------------------------------------------------------------------


def run_overfitting(
    task: str = "classification",
    depths: list[int | None] | None = None,
) -> dict:
    """
    Обучение DecisionTree с разной глубиной на одной из задач.
    Возвращает Таблицу 11 (глубина, train, test) и рисунок с обеими кривыми.
    """
    if depths is None:
        depths = OVERFIT_DEPTHS

    X, y_reg, y_clf, _feature_cols, num_cols, cat_cols = build_dataset()
    X, y_reg, y_clf = sample_dataset(X, y_reg, y_clf)

    if task == "regression":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        metric_name = "MAE"
    elif task == "classification":
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_clf,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y_clf,
        )
        metric_name = "F1 macro"
    else:
        raise ValueError("task must be 'regression' or 'classification'")

    rows = []
    for depth in depths:
        if task == "regression":
            est = DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)
        else:
            est = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)

        pipe = Pipeline(
            [
                ("preprocessor", make_preprocessor(num_cols, cat_cols)),
                ("model", est),
            ]
        )
        pipe.fit(X_train, y_train)
        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)

        if task == "regression":
            train_score = mean_absolute_error(y_train, train_pred)
            test_score = mean_absolute_error(y_test, test_pred)
        else:
            train_score = f1_score(
                y_train, train_pred, average="macro", zero_division=0
            )
            test_score = f1_score(y_test, test_pred, average="macro", zero_division=0)

        rows.append(
            {
                "depth": "без ограничения" if depth is None else depth,
                "depth_num": 99 if depth is None else depth,
                "train": float(train_score),
                "test": float(test_score),
            }
        )

    t11 = pd.DataFrame(rows)
    t11_show = t11[["depth", "train", "test"]].rename(
        columns={
            "depth": "Глубина дерева",
            "train": "Обучающая часть",
            "test": "Тестовая часть",
        }
    )

    out_path = PLOTS_DIR / "lr3_11_overfitting.png"
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        t11["depth_num"],
        t11["train"],
        marker="o",
        color="steelblue",
        label="Обучающая часть",
    )
    ax.plot(
        t11["depth_num"],
        t11["test"],
        marker="o",
        color="darkorange",
        label="Тестовая часть",
    )
    ax.set_xticks(t11["depth_num"])
    ax.set_xticklabels([str(d) for d in t11["depth"]])
    ax.set_xlabel("Глубина дерева")
    ax.set_ylabel(metric_name)
    ax.set_title(f"Переобучение дерева решений ({task}, {metric_name})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"\n### Таблица 11. Переобучение дерева ({task}, метрика {metric_name})")
    print(t11_show.round(4).to_markdown(index=False))
    print(f"Рисунок: {out_path}")

    return {
        "table_11": t11_show,
        "chart": str(out_path),
        "metric": metric_name,
        "task": task,
    }


def train_api_model() -> dict:
    """
    Облегчённая модель для /predict на 7 исходных полях.
    Признаки строятся из тех же исходных полей, что вводит человек в окне.
    """
    from sklearn.metrics import f1_score as _f1
    from sklearn.model_selection import train_test_split as _split

    clean_path = config.PROCESSED_DIR / "clean.parquet"
    if not clean_path.exists():
        raise FileNotFoundError(f"Не найден {clean_path}. Выполните ЛР1.")

    df = pd.read_parquet(
        clean_path,
        columns=[
            "site_country",
            "lat_wgs84",
            "lon_wgs84",
            "upstream_basin_area",
            "obs_date",
            "site_name",
            "obs_time",
            "is_outlier",
        ],
        engine="pyarrow",
    )
    df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE).reset_index(
        drop=True
    )

    d = pd.to_datetime(df["obs_date"], errors="coerce")
    texts = df["site_name"].astype("string").fillna("")
    cleaned = (
        texts.str.lower()
        .str.replace(r"<[^>]+>", " ", regex=True)
        .str.replace(r"[^a-zа-я0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    t = df["obs_time"].astype("string")
    hour = t.str.extract(r"^(\d{1,2}):")[0]

    X = pd.DataFrame(
        {
            "lat_wgs84": pd.to_numeric(df["lat_wgs84"], errors="coerce"),
            "lon_wgs84": pd.to_numeric(df["lon_wgs84"], errors="coerce"),
            "upstream_basin_area": pd.to_numeric(
                df["upstream_basin_area"], errors="coerce"
            ),
            "site_country": df["site_country"]
            .astype("string")
            .fillna("missing")
            .astype("object"),
            "year": d.dt.year.astype("float64"),
            "month": d.dt.month.astype("float64"),
            "day_of_week": d.dt.day_of_week.astype("float64"),
            "text_len": texts.str.len().fillna(0).astype("float64"),
            "word_count": cleaned.str.split().str.len().fillna(0).astype("float64"),
            "has_water_object": cleaned.str.contains(
                r"\b(?:river|stream|lake|lagoon|creek|canal|channel|basin|reservoir|estuary)\b",
                regex=True,
                na=False,
            ).astype("float64"),
            "has_year_or_code": cleaned.str.contains(
                r"(?:\b(?:19|20)\d{2}\b|\b[a-z]{2,6}\d{2,6}\b)",
                regex=True,
                na=False,
            ).astype("float64"),
            "hour": pd.to_numeric(hour, errors="coerce"),
        }
    )
    y = pd.to_numeric(df["is_outlier"], errors="coerce").fillna(0).astype(int)

    num_cols = [c for c in X.columns if c != "site_country"]
    cat_cols = ["site_country"]

    X_train, X_test, y_train, y_test = _split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    pipe = Pipeline(
        [
            ("preprocessor", make_preprocessor(num_cols, cat_cols)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=50,
                    max_depth=12,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    f1 = float(_f1(y_test, pred, average="macro", zero_division=0))

    out_path = MODELS_DIR / "classifier_api.joblib"
    joblib.dump(pipe, out_path)

    metrics_path = MODELS_DIR / "api_model_metrics.json"
    metrics = {
        "model": "classifier_api.joblib",
        "target": "is_outlier",
        "features": list(X.columns),
        "f1_macro_test": f1,
        "full_model_f1_macro_test": 0.7302,
        "baseline_f1_macro_test": 0.4781,
    }
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Облегчённая модель для /predict ===")
    print(f"Признаков: {len(X.columns)} (num={len(num_cols)}, cat={len(cat_cols)})")
    print(f"F1 macro (test): {f1:.4f}")
    print(f"Сохранено: {out_path}")
    print(f"Метрики: {metrics_path}")
    return metrics


def main() -> None:
    run_models()
    run_overfitting(task="classification")
    train_api_model()


if __name__ == "__main__":
    main()
