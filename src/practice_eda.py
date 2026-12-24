"""Учебная практика: полный цикл EDA, моделей, кластеризации и интерпретации (GRQA DOC)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    auc,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier

from src import config

TARGET_REG = "obs_value"
TARGET_CLF = "is_outlier"
KEY_COL = "obs_id"
RANDOM_STATE = 42
SAMPLE_CLUSTER = 50_000

PLOTS_DIR = config.PROJECT_ROOT / "plots" / "practice"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR = config.PROJECT_ROOT / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    clean_path = config.PROCESSED_DIR / "clean.parquet"
    features_path = config.PROCESSED_DIR / "features.parquet"
    if not clean_path.exists():
        raise FileNotFoundError(f"Нет {clean_path}. Выполните ЛР1.")
    if not features_path.exists():
        raise FileNotFoundError(
            f"Нет {features_path}. Выполните: poetry run python -m src.features"
        )
    clean = pd.read_parquet(clean_path, engine="pyarrow")
    features = pd.read_parquet(features_path, engine="pyarrow")
    return clean, features


def numeric_cols(df: pd.DataFrame, exclude: set[str] | None = None) -> list[str]:
    exclude = exclude or set()
    return [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in exclude and df[c].nunique(dropna=True) > 1
    ]


def stage1_eda(clean: pd.DataFrame, features: pd.DataFrame) -> dict:
    """Профилирование, гистограммы, пропуски, выбросы, корреляции."""
    out: dict = {}
    lines: list[str] = []
    lines.append("## Этап 1. Подготовка данных и EDA\n")

    # 1. Профилирование
    dtypes = clean.dtypes.astype(str).value_counts().to_dict()
    missing = clean.isna().sum().sort_values(ascending=False)
    missing_pct = (clean.isna().mean() * 100).round(2).sort_values(ascending=False)
    dup = int(clean.duplicated().sum())

    profile = pd.DataFrame(
        {
            "dtype": clean.dtypes.astype(str),
            "missing": clean.isna().sum(),
            "missing_pct": (clean.isna().mean() * 100).round(2),
            "nunique": clean.nunique(dropna=True),
        }
    ).sort_values("missing_pct", ascending=False)
    profile.to_csv(DOCS_DIR / "practice_profile.csv", encoding="utf-8")

    lines.append("### 1. Профилирование\n")
    lines.append(f"- Строк: {len(clean)}, столбцов: {clean.shape[1]}.")
    lines.append(f"- Типы: {dtypes}.")
    lines.append(f"- Полных дубликатов: {dup}.")
    top_missing = missing_pct.head(10)
    lines.append("- Топ-10 столбцов по доле пропусков:")
    for col, pct in top_missing.items():
        lines.append(f"  - `{col}`: {pct}% ({int(missing[col])} строк)")
    lines.append("")

    # 2. Гистограммы числовых + скошенность
    num_all = numeric_cols(clean, exclude={TARGET_CLF})
    skew_tbl = pd.DataFrame(
        {
            "skew": clean[num_all].skew(),
            "mean": clean[num_all].mean(),
            "median": clean[num_all].median(),
        }
    ).sort_values("skew", key=lambda s: s.abs(), ascending=False)
    skew_tbl.to_csv(DOCS_DIR / "practice_skew.csv", encoding="utf-8")

    n = len(num_all)
    cols_grid = 4
    rows_grid = int(np.ceil(n / cols_grid))
    fig, axes = plt.subplots(
        rows_grid, cols_grid, figsize=(4 * cols_grid, 3 * rows_grid)
    )
    axes = np.array(axes).reshape(-1)
    for i, c in enumerate(num_all):
        s = pd.to_numeric(clean[c], errors="coerce").dropna()
        axes[i].hist(s, bins=40, color="steelblue")
        axes[i].set_title(f"{c}\nskew={skew_tbl.loc[c, 'skew']:.2f}", fontsize=9)
        axes[i].tick_params(labelsize=7)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.tight_layout()
    hist_path = PLOTS_DIR / "01_hist_numeric.png"
    fig.savefig(hist_path, dpi=130)
    plt.close(fig)

    skewed = skew_tbl[skew_tbl["skew"].abs() > 1].index.tolist()
    lines.append("### 2. Распределения числовых признаков\n")
    lines.append(
        f"- Построены гистограммы для {n} числовых столбцов: `{hist_path.name}`."
    )
    lines.append(
        f"- Сильно скошенные (|skew| > 1): {', '.join(skewed) if skewed else 'нет'}."
    )
    lines.append(
        "- Для `obs_value`: среднее "
        f"{skew_tbl.loc[TARGET_REG, 'mean']:.3f}, медиана "
        f"{skew_tbl.loc[TARGET_REG, 'median']:.3f}, skew "
        f"{skew_tbl.loc[TARGET_REG, 'skew']:.2f} — распределение скошено вправо."
    )
    lines.append("")

    # 3. Пропуски: тепловая карта + IQR выбросы
    sample_missing = clean.isna().head(2000).T
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 2]}
    )
    top15 = missing_pct.head(15)
    ax1.barh(top15.index[::-1], top15.values[::-1], color="indianred")
    ax1.set_xlabel("Доля пропусков, %")
    ax1.set_title("Топ-15 столбцов по пропускам")
    ax1.tick_params(labelsize=7)

    im = ax2.imshow(
        sample_missing.values, aspect="auto", cmap="Greys", interpolation="nearest"
    )
    ax2.set_yticks(range(len(sample_missing.index)))
    ax2.set_yticklabels(sample_missing.index, fontsize=5)
    ax2.set_xlabel("Первые 2000 строк")
    ax2.set_title("Тепловая карта пропусков (2000 строк × столбцы)")
    fig.colorbar(im, ax=ax2, label="NaN = 1")
    fig.tight_layout()
    miss_path = PLOTS_DIR / "02_missing_heatmap.png"
    fig.savefig(miss_path, dpi=130)
    plt.close(fig)

    # IQR выбросы
    iqr_rows = []
    for c in num_all:
        s = pd.to_numeric(clean[c], errors="coerce").dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((s < low) | (s > high)).sum())
        iqr_rows.append(
            {
                "column": c,
                "q1": q1,
                "q3": q3,
                "low": low,
                "high": high,
                "outliers": cnt,
                "share_pct": round(cnt / len(s) * 100, 2),
            }
        )
    iqr_tbl = pd.DataFrame(iqr_rows).sort_values("share_pct", ascending=False)
    iqr_tbl.to_csv(DOCS_DIR / "practice_iqr_outliers.csv", index=False)

    lines.append("### 3. Пропуски и выбросы\n")
    lines.append(f"- Тепловая карта пропусков и бар-чарт: `{miss_path.name}`.")
    lines.append(
        "- Наибольшая доля пропусков — в метаданных источников "
        f"({', '.join(top_missing.head(3).index)})."
    )
    top_out = iqr_tbl.head(5)
    lines.append("- IQR-выбросы (доля строк):")
    for _, r in top_out.iterrows():
        lines.append(
            f"  - `{r['column']}`: {r['share_pct']}% ({int(r['outliers'])} строк)"
        )
    lines.append("")

    # 4. Корреляции
    corr_p = clean[num_all].corr(method="pearson")
    corr_s = clean[num_all].corr(method="spearman")

    for name, cm in (("pearson", corr_p), ("spearman", corr_s)):
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cm.columns)))
        ax.set_xticklabels(cm.columns, rotation=90, fontsize=7)
        ax.set_yticks(range(len(cm.index)))
        ax.set_yticklabels(cm.index, fontsize=7)
        ax.set_title(f"Корреляции ({name})")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"03_corr_{name}.png", dpi=130)
        plt.close(fig)

    pairs = []
    cols = list(corr_p.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr_p.loc[cols[i], cols[j]]
            if pd.notna(v) and abs(v) > 0.7:
                pairs.append((cols[i], cols[j], round(float(v), 3)))
    pairs.sort(key=lambda t: abs(t[2]), reverse=True)

    target_corr = (
        corr_p[TARGET_REG]
        .drop(TARGET_REG)
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )
    lines.append("### 4. Корреляции\n")
    lines.append(
        "- Тепловые карты Пирсона и Спирмена: "
        "`03_corr_pearson.png`, `03_corr_spearman.png`."
    )
    if pairs:
        lines.append("- Пары с |r| > 0.7 (Пирсон):")
        for a, b, v in pairs[:10]:
            lines.append(f"  - `{a}` — `{b}`: r = {v}")
    else:
        lines.append("- Пар с |r| > 0.7 не найдено.")
    lines.append("- Топ-5 корреляций с целевым `obs_value` (Пирсон):")
    for col, v in target_corr.head(5).items():
        lines.append(f"  - `{col}`: r = {float(v):.3f}")
    lines.append("")

    out["profile"] = profile
    out["skew"] = skew_tbl
    out["iqr"] = iqr_tbl
    out["pairs"] = pairs
    out["target_corr"] = target_corr
    out["charts"] = [
        str(hist_path),
        str(miss_path),
        str(PLOTS_DIR / "03_corr_pearson.png"),
        str(PLOTS_DIR / "03_corr_spearman.png"),
    ]
    return {"lines": lines, "out": out}


def stage1_preprocess(features: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """Предобработка для моделей: пропуски, винсоризация, масштаб, one-hot."""
    lines: list[str] = []
    lines.append("### 5. Предварительная обработка\n")

    df = features.copy()
    if TARGET_CLF not in df.columns:
        outlier = clean[[KEY_COL, TARGET_CLF]].copy()
        df = df.merge(outlier, on=KEY_COL, how="left")

    feature_cols = [c for c in features.columns if c not in (KEY_COL, TARGET_REG)]
    cat_cols = [
        c
        for c in feature_cols
        if df[c].dtype == "object" or str(df[c].dtype).startswith("string")
    ]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # винсоризация числовых (1-99 перцентиль) и заполнение медианой
    X_num = df[num_cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    lows = X_num.quantile(0.01)
    highs = X_num.quantile(0.99)
    X_num = X_num.clip(lower=lows, upper=highs, axis=1)
    medians = X_num.median()
    X_num = X_num.fillna(medians)

    scaler = StandardScaler()
    X_num_scaled = pd.DataFrame(
        scaler.fit_transform(X_num), columns=num_cols, index=df.index
    )

    X_cat = df[cat_cols].astype("string").fillna("missing")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat_ohe = pd.DataFrame(
        ohe.fit_transform(X_cat),
        columns=[
            f"{c}_{v}" for c, vals in zip(cat_cols, ohe.categories_) for v in vals
        ],
        index=df.index,
    )

    X = pd.concat([X_num_scaled, X_cat_ohe], axis=1)
    y_reg = pd.to_numeric(df[TARGET_REG], errors="coerce")
    y_clf = pd.to_numeric(df.get(TARGET_CLF, 0), errors="coerce").fillna(0).astype(int)

    lines.append(
        f"- Числовых признаков: {len(num_cols)}, категориальных: {len(cat_cols)} "
        f"(`{', '.join(cat_cols)}`)."
    )
    lines.append(
        "- Винсоризация 1–99%, заполнение медианой, StandardScaler; one-hot для категорий."
    )
    lines.append(f"- Итоговая матрица признаков: {X.shape}.")

    out_path = config.PROCESSED_DIR / "practice_prepared.parquet"
    prepared = X.copy()
    prepared[KEY_COL] = df[KEY_COL].astype("string").values
    prepared[TARGET_REG] = y_reg.values
    prepared[TARGET_CLF] = y_clf.values
    prepared.to_parquet(out_path, index=False, engine="pyarrow")
    lines.append(f"- Подготовленный набор сохранён: `{out_path.name}`.")

    return {
        "lines": lines,
        "X": X,
        "y_reg": y_reg,
        "y_clf": y_clf,
        "prepared_path": str(out_path),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def stage2_models(prep: dict) -> dict:
    lines: list[str] = []
    lines.append("## Этап 2. Построение моделей\n")

    X = prep["X"]
    y_reg = prep["y_reg"]
    y_clf = prep["y_clf"]
    num_cols = prep["num_cols"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=RANDOM_STATE
    )

    # --- Регрессия ---
    reg_rows = []
    models_reg = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso": Lasso(alpha=0.001, max_iter=5000, random_state=RANDOM_STATE),
    }
    for name, model in models_reg.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        reg_rows.append(
            {
                "model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "MSE": mean_squared_error(y_test, pred),
                "R2": r2_score(y_test, pred),
            }
        )

    # Полиномиальная на топ-5 числовых
    corr = X_train[num_cols].corrwith(y_train).abs().sort_values(ascending=False)
    top5 = corr.head(5).index.tolist()
    poly = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
        ]
    )
    poly.fit(X_train[top5], y_train)
    pred_poly = poly.predict(X_test[top5])
    reg_rows.append(
        {
            "model": "Polynomial(deg=2, top5)+Ridge",
            "MAE": mean_absolute_error(y_test, pred_poly),
            "MSE": mean_squared_error(y_test, pred_poly),
            "R2": r2_score(y_test, pred_poly),
        }
    )
    reg_tbl = pd.DataFrame(reg_rows).sort_values("MAE")
    reg_tbl.to_csv(DOCS_DIR / "practice_regression.csv", index=False)

    best_reg = reg_tbl.iloc[0]
    lines.append("### 1. Регрессия `obs_value`\n")
    lines.append("- Train/test 80/20 (`random_state=42`), метрики на тесте:")
    for _, r in reg_tbl.iterrows():
        lines.append(
            f"  - {r['model']}: MAE={r['MAE']:.3f}, MSE={r['MSE']:.3f}, R2={r['R2']:.3f}"
        )
    lines.append(
        f"- Лучшая модель по MAE: **{best_reg['model']}** "
        f"(MAE={best_reg['MAE']:.3f}, R2={best_reg['R2']:.3f})."
    )
    lines.append("")

    # --- Классификация ---
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
    )
    clf_models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6, class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    clf_rows = []
    roc_data = {}
    for name, model in clf_models.items():
        model.fit(X_train_c, y_train_c)
        pred = model.predict(X_test_c)
        proba = (
            model.predict_proba(X_test_c)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )
        cm = confusion_matrix(y_test_c, pred)
        fpr, tpr, _ = (
            roc_curve(y_test_c, proba) if proba is not None else (None, None, None)
        )
        auc_val = auc(fpr, tpr) if fpr is not None else np.nan
        roc_data[name] = (fpr, tpr, auc_val)
        clf_rows.append(
            {
                "model": name,
                "accuracy": (pred == y_test_c).mean(),
                "roc_auc": auc_val,
                "confusion_matrix": cm.tolist(),
            }
        )
    clf_tbl = pd.DataFrame(clf_rows)
    clf_tbl.to_csv(DOCS_DIR / "practice_classification.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        if fpr is not None:
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title("ROC-кривые классификации is_outlier")
    ax.legend()
    fig.tight_layout()
    roc_path = PLOTS_DIR / "05_roc.png"
    fig.savefig(roc_path, dpi=130)
    plt.close(fig)

    best_clf = clf_tbl.sort_values("roc_auc", ascending=False).iloc[0]
    lines.append("### 2. Классификация `is_outlier`\n")
    lines.append("- Train/test 80/20, стратифицированно по `is_outlier`:")
    for _, r in clf_tbl.iterrows():
        cm = r["confusion_matrix"]
        lines.append(
            f"  - {r['model']}: accuracy={r['accuracy']:.3f}, ROC AUC={r['roc_auc']:.3f}, "
            f"confusion_matrix={cm}"
        )
    lines.append(
        f"- Лучшая модель по ROC AUC: **{best_clf['model']}** (AUC={best_clf['roc_auc']:.3f})."
    )
    lines.append(f"- ROC-кривая: `{roc_path.name}`.")
    lines.append("")

    return {
        "lines": lines,
        "reg_table": reg_tbl,
        "clf_table": clf_tbl,
        "roc_path": str(roc_path),
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def stage2_clusters(prep: dict, features: pd.DataFrame) -> dict:
    lines: list[str] = []
    lines.append("### 3. Кластерный анализ\n")

    num_cols = prep["num_cols"]
    X_cl = prep["X"][num_cols].copy()
    if len(X_cl) > SAMPLE_CLUSTER:
        X_cl = X_cl.sample(n=SAMPLE_CLUSTER, random_state=RANDOM_STATE).reset_index(
            drop=True
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cl)

    rows = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=min(10_000, len(X_scaled)))
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": sil})
    k_tbl = pd.DataFrame(rows)
    k_tbl.to_csv(DOCS_DIR / "practice_kmeans_k.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(k_tbl["k"], k_tbl["inertia"], marker="o", color="steelblue")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Инерция", color="steelblue")
    ax2 = ax1.twinx()
    ax2.plot(k_tbl["k"], k_tbl["silhouette"], marker="o", color="darkorange")
    ax2.set_ylabel("Силуэт", color="darkorange")
    ax1.set_title("KMeans: локоть и силуэт")
    fig.tight_layout()
    k_path = PLOTS_DIR / "06_elbow_silhouette.png"
    fig.savefig(k_path, dpi=130)
    plt.close(fig)

    best_k = int(k_tbl.loc[k_tbl["silhouette"].idxmax(), "k"])
    model = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    labels = model.fit_predict(X_scaled)

    # профили
    prof = pd.DataFrame(X_cl)
    prof["cluster"] = labels
    means = prof.groupby("cluster")[num_cols].mean()
    overall = pd.Series(X_scaled.mean(axis=0), index=num_cols)
    z_means = (means - overall) / pd.Series(
        X_scaled.std(axis=0), index=num_cols
    ).replace(0, 1)

    cluster_rows = []
    for cl in sorted(z_means.index):
        row = z_means.loc[cl]
        top_pos = row.sort_values(ascending=False).head(3)
        top_neg = row.sort_values().head(3)
        cluster_rows.append(
            {
                "cluster": int(cl),
                "n": int((labels == cl).sum()),
                "top_high": ", ".join(f"{k} ({v:+.2f})" for k, v in top_pos.items()),
                "top_low": ", ".join(f"{k} ({v:+.2f})" for k, v in top_neg.items()),
            }
        )
    cl_tbl = pd.DataFrame(cluster_rows)
    cl_tbl.to_csv(DOCS_DIR / "practice_clusters.csv", index=False)

    lines.append(
        f"- Выборка для KMeans: {len(X_cl)} строк, {len(num_cols)} числовых признаков."
    )
    lines.append(
        f"- По максимальному силуэту выбрано **k = {best_k}** "
        f"(silhouette={k_tbl.loc[k_tbl['k'] == best_k, 'silhouette'].values[0]:.3f})."
    )
    lines.append(f"- Рисунок: `{k_path.name}`.")
    for _, r in cl_tbl.iterrows():
        lines.append(
            f"  - Кластер {r['cluster']} (n={r['n']}): высокие {r['top_high']}; "
            f"низкие {r['top_low']}."
        )
    lines.append("")

    return {
        "lines": lines,
        "k_table": k_tbl,
        "best_k": best_k,
        "cluster_table": cl_tbl,
        "k_path": str(k_path),
        "X_scaled": X_scaled,
        "labels": labels,
        "X_sample": X_cl,
    }


def stage3_interpret(prep: dict, clusters: dict, clean: pd.DataFrame) -> dict:
    lines: list[str] = []
    lines.append("## Этап 3. Интерпретация и визуализация\n")

    X_scaled = clusters["X_scaled"]
    labels = clusters["labels"]

    # PCA
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    comps = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        comps[:, 0], comps[:, 1], c=labels, cmap="tab10", s=6, alpha=0.6
    )
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}% дисперсии)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}% дисперсии)")
    ax.set_title("PCA: кластеры KMeans")
    ax.legend(*scatter.legend_elements(), title="Кластер")
    fig.tight_layout()
    pca_path = PLOTS_DIR / "07_pca_clusters.png"
    fig.savefig(pca_path, dpi=130)
    plt.close(fig)

    lines.append("### 1. PCA\n")
    lines.append(
        f"- PC1 = {var[0] * 100:.1f}%, PC2 = {var[1] * 100:.1f}%, "
        f"суммарно {var.sum() * 100:.1f}%."
    )
    lines.append(f"- График: `{pca_path.name}`.")
    lines.append("")

    # Isolation Forest
    iso = IsolationForest(
        n_estimators=100, contamination=0.05, random_state=RANDOM_STATE
    )
    iso_pred = iso.fit_predict(X_scaled)
    iso_score = iso.decision_function(X_scaled)
    anomaly_mask = iso_pred == -1

    # связываем обратно с obs_id/obs_value, если есть
    sample = clusters["X_sample"].copy()
    sample["anomaly"] = anomaly_mask
    sample["score"] = iso_score
    top_anom = sample[sample["anomaly"]].sort_values("score").head(10)

    # попробуем добавить obs_value/is_outlier по индексу, если сохранились
    # (X_sample — подвыборка X, индекс сброшен; для отчёта достаточно признаков)
    anom_path = PLOTS_DIR / "08_isolation_forest.png"
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        comps[~anomaly_mask, 0],
        comps[~anomaly_mask, 1],
        s=4,
        alpha=0.4,
        label="норма",
        color="steelblue",
    )
    ax.scatter(
        comps[anomaly_mask, 0],
        comps[anomaly_mask, 1],
        s=8,
        alpha=0.9,
        label="аномалии",
        color="red",
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Isolation Forest: аномалии на PCA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(anom_path, dpi=130)
    plt.close(fig)

    lines.append("### 2. Поиск аномалий (Isolation Forest)\n")
    lines.append(
        f"- Доля аномалий: {anomaly_mask.mean() * 100:.1f}% "
        f"({int(anomaly_mask.sum())} из {len(X_scaled)})."
    )
    lines.append("- Аномалии на PCA выделены красным: `08_isolation_forest.png`.")
    lines.append("- Примеры 5 самых аномальных записей (по признакам):")
    for i, (_, row) in enumerate(top_anom.head(5).iterrows(), 1):
        vals = ", ".join(f"{c}={row[c]:.2f}" for c in prep["num_cols"][:6])
        lines.append(f"  - {i}: {vals}")
    lines.append(
        "- Гипотезы: аномалии соответствуют экстремальным координатам, "
        "очень большим площадям водосбора и высоким значениям DOC; "
        "такие записи требуют проверки исходных данных/методик."
    )
    lines.append("")

    return {
        "lines": lines,
        "pca_path": str(pca_path),
        "anom_path": str(anom_path),
        "anomaly_share": float(anomaly_mask.mean()),
    }


def main() -> None:
    clean, features = load_all()
    s1 = stage1_eda(clean, features)
    prep = stage1_preprocess(features, clean)
    s2 = stage2_models(prep)
    cl = stage2_clusters(prep, features)
    s3 = stage3_interpret(prep, cl, clean)

    report = []
    report += s1["lines"]
    report += prep["lines"]
    report += s2["lines"]
    report += cl["lines"]
    report += s3["lines"]
    report.append("## Ключевые выводы\n")
    report.append(
        "- EDA: распределение `obs_value` сильно скошено вправо; "
        "метаданные источников содержат основную долю пропусков; "
        "IQR-выбросы сосредоточены в `obs_value` и площади водосбора."
    )
    report.append(
        "- Модели: сравнить MAE/R2 регрессии и ROC AUC классификации "
        "(см. таблицы выше); лучшие модели — по метрикам."
    )
    report.append(
        "- Кластеры: сегменты различаются географией, полнотой метаданных и "
        "уровнем DOC; для инженера-технолога это означает необходимость "
        "учитывать страну/станцию и полноту описаний при анализе качества воды."
    )
    report.append(
        "- Аномалии: по Isolation Forest — экстремальные координаты/площади/значения DOC; "
        "требуют ручной проверки."
    )

    out_md = DOCS_DIR / "practice_report.md"
    out_md.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Готово. Отчёт: {out_md}")
    print(f"Графики: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
