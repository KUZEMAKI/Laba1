"""ЛР3, часть 5: модели (регрессия, классификация, baseline, переобучение, важность)."""

from __future__ import annotations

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


def get_feature_names(model: Pipeline) -> list[str]:
    pre = model.named_steps["preprocessor"]
    return list(pre.get_feature_names_out())


def save_feature_importance(model: Pipeline, out_csv: Path) -> pd.DataFrame | None:
    names = get_feature_names(model)
    est = model.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        imp = est.feature_importances_
    elif hasattr(est, "coef_"):
        coef = est.coef_
        imp = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return None
    df = (
        pd.DataFrame({"feature": names, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    df.to_csv(out_csv, index=False)
    return df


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

    key_map = {"Baseline": "baseline", "Линейная": "linear", "Деревья": "tree"}
    saved_models = {}
    for name, model in reg_models.items():
        saved_models[f"{key_map[name]}_reg"] = str(
            save_model(model, f"{key_map[name]}_reg")
        )
    for name, model in clf_models.items():
        saved_models[f"{key_map[name]}_clf"] = str(
            save_model(model, f"{key_map[name]}_clf")
        )

    imp_reg = save_feature_importance(
        reg_models["Деревья"], MODELS_DIR / "feature_importance_reg.csv"
    )
    imp_clf = save_feature_importance(
        clf_models["Деревья"], MODELS_DIR / "feature_importance_clf.csv"
    )
    if imp_reg is not None:
        imp_reg.to_csv(MODELS_DIR / "feature_importance.csv", index=False)

    print("\nСохранённые модели:")
    for k, v in saved_models.items():
        print(f"  {k}: {v}")
    print(
        f"Важность признаков (регрессия): {MODELS_DIR / 'feature_importance_reg.csv'}"
    )
    print(
        f"Важность признаков (классификация): {MODELS_DIR / 'feature_importance_clf.csv'}"
    )

    return {
        "table_10": t10,
        "df_reg": df_reg,
        "df_clf": df_clf,
        "extra_reg": extra_reg,
        "extra_clf": extra_clf,
        "confusion_matrix": cm,
        "cm_path": str(cm_path),
        "saved_models": saved_models,
        "imp_reg": imp_reg,
        "imp_clf": imp_clf,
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


def main() -> None:
    run_models()
    run_overfitting(task="classification")


if __name__ == "__main__":
    main()
