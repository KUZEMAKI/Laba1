"""ЛР3, часть 4: сегменты (StandardScaler, KMeans, DBSCAN, PCA, интерпретация)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src import config

TARGET_COL = "obs_value"
KEY_COL = "obs_id"

SAMPLE_SIZE = 50_000
RANDOM_STATE = 42

K_MIN = 2
K_MAX = 10
K_TABLE_MAX = 8  # в Таблицу 8 попадают k = 2..8
K_RANGE_CHOICE = (2, 8)  # диапазон для автовыбора k по силуэту

DBSCAN_SAMPLE_SIZE = 10_000
DBSCAN_MIN_SAMPLES = 5
NOISE_MAX = 0.20  # доля шума не больше 20%

PLOTS_DIR = config.PROJECT_ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_NAMES = {
    0: "Канадские водные объекты",
    1: "Крупные страны с непрерывным рядом (западные долготы)",
    2: "Крупные страны с высокими значениями DOC",
    3: "Северные станции без площади водосбора",
    4: "Станции USGS (США)",
    5: "Подробные описания станций",
}


def load_features() -> pd.DataFrame:
    """Загружает витрину признаков из ЛР3 (Шаг 8)."""
    path = config.PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Выполните: poetry run python -m src.features"
        )
    return pd.read_parquet(path, engine="pyarrow")


def load_clusters() -> pd.DataFrame:
    """Загружает метки кластеров (obs_id, cluster)."""
    path = config.PROCESSED_DIR / "clusters.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден {path}. Выполните: poetry run python -m src.clusters"
        )
    return pd.read_parquet(path, engine="pyarrow")


def feature_matrix(features: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Числовая матрица для кластеризации: без ключа и цели, пропуски -> медиана."""
    drop_cols = {KEY_COL, TARGET_COL}
    num_cols = [
        c
        for c in features.select_dtypes(include=[np.number]).columns
        if c not in drop_cols
    ]
    X = features[num_cols].astype("float64").copy()
    medians = X.median()
    X = X.fillna(medians)
    return X, num_cols


def sample_rows(
    features: pd.DataFrame,
    n: int = SAMPLE_SIZE,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Случайная выборка строк с фиксированным random_state (индекс сохраняется)."""
    if len(features) <= n:
        return features.copy()
    return features.sample(n=n, random_state=seed)


def k_search(
    X_scaled: np.ndarray,
    k_min: int = K_MIN,
    k_max: int = K_MAX,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Перебор KMeans: инерция (локоть) и силуэт."""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(10_000, len(X_scaled)),
            random_state=seed,
        )
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(sil),
            }
        )
    return pd.DataFrame(rows)


def dbscan_search(
    X_scaled: np.ndarray,
    sample_size: int = DBSCAN_SAMPLE_SIZE,
    min_samples: int = DBSCAN_MIN_SAMPLES,
    max_noise: float = NOISE_MAX,
) -> dict:
    """
    Подбор eps для DBSCAN: кандидаты по квантилям k-расстояний;
    выбирается eps с долей шума <= max_noise (и >= 2 кластеров, если возможно).
    """
    n = min(sample_size, len(X_scaled))
    sub = X_scaled[:n]

    nn = NearestNeighbors(n_neighbors=min_samples).fit(sub)
    dist, _ = nn.kneighbors(sub)
    kdist = dist[:, -1]

    quantiles = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]
    candidates = np.unique(np.quantile(kdist, quantiles))

    results = []
    for eps in candidates:
        labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(sub)
        noise_share = float((labels == -1).mean())
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

        sil = np.nan
        mask = labels != -1
        if n_clusters >= 2 and mask.sum() > 1:
            try:
                sil = float(
                    silhouette_score(
                        sub[mask],
                        labels[mask],
                        sample_size=min(10_000, int(mask.sum())),
                        random_state=RANDOM_STATE,
                    )
                )
            except ValueError:
                sil = np.nan

        results.append(
            {
                "eps": float(eps),
                "n_clusters": int(n_clusters),
                "noise_share": noise_share,
                "silhouette": sil,
            }
        )

    df = pd.DataFrame(results)

    feasible = df[df["noise_share"] <= max_noise]
    if not feasible.empty:
        feasible2 = feasible[feasible["n_clusters"] >= 2]
        if not feasible2.empty:
            best = feasible2.sort_values(
                ["silhouette", "n_clusters"], ascending=[False, False]
            ).iloc[0]
        else:
            best = feasible.sort_values(
                ["n_clusters", "noise_share"], ascending=[False, True]
            ).iloc[0]
    else:
        best = df.sort_values("noise_share").iloc[0]
        print(
            "Внимание: не найден eps с долей шума <= 20%; "
            f"взят минимальный шум ({best['noise_share'] * 100:.1f}%)"
        )

    return {
        "eps": float(best["eps"]),
        "n_clusters": int(best["n_clusters"]),
        "noise_share": float(best["noise_share"]),
        "silhouette": float(best["silhouette"])
        if pd.notna(best["silhouette"])
        else np.nan,
        "all_candidates": df,
    }


def choose_k(
    table_k: pd.DataFrame,
    k_min: int = K_RANGE_CHOICE[0],
    k_max: int = K_RANGE_CHOICE[1],
) -> int:
    """Выбор k: максимум силуэта в диапазоне 2..8."""
    sub = table_k[(table_k["k"] >= k_min) & (table_k["k"] <= k_max)]
    if sub.empty:
        sub = table_k
    return int(sub.loc[sub["silhouette"].idxmax(), "k"])


def plot_elbow_silhouette(
    table_k: pd.DataFrame,
    chosen_k: int | None = None,
    out_path: str | Path | None = None,
) -> Path:
    """Рисунок: локоть (инерция) и силуэт по k."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_08_elbow_silhouette.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(table_k["k"], table_k["inertia"], marker="o", color="steelblue")
    ax1.set_xlabel("Число кластеров k")
    ax1.set_ylabel("Инерция", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(table_k["k"], table_k["silhouette"], marker="o", color="darkorange")
    ax2.set_ylabel("Силуэт", color="darkorange")
    ax2.tick_params(axis="y", labelcolor="darkorange")

    if chosen_k is not None:
        ax1.axvline(chosen_k, color="green", linestyle="--", label=f"k={chosen_k}")
        ax1.legend(loc="upper right")

    ax1.set_title("Метод локтя (инерция) и силуэт по k")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def fit_clusters(
    X_scaled: np.ndarray,
    k: int,
    seed: int = RANDOM_STATE,
) -> tuple[KMeans, np.ndarray]:
    """Финальная модель KMeans на выбранном k."""
    model = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = model.fit_predict(X_scaled)
    return model, labels


def cluster_profile(
    features_sample: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    scaler: StandardScaler,
) -> pd.DataFrame:
    """Профиль кластеров: размер, доля, медиана/среднее цели, отличающие признаки."""
    d = features_sample.copy()
    d["_cluster"] = labels

    med = features_sample[feature_cols].astype("float64").median()
    X_base = features_sample[feature_cols].astype("float64").fillna(med).to_numpy()
    overall = pd.Series(scaler.transform(X_base).mean(axis=0), index=feature_cols)

    n_total = len(d)
    rows = []
    for cl, part in d.groupby("_cluster"):
        X_part = part[feature_cols].astype("float64").fillna(med).to_numpy()
        z_mean = pd.Series(scaler.transform(X_part).mean(axis=0), index=feature_cols)
        diff = (z_mean - overall).abs().sort_values(ascending=False)
        top_feats = ", ".join(f"{name} ({diff[name]:+.2f})" for name in diff.index[:3])
        rows.append(
            {
                "Кластер": int(cl),
                "Записей": len(part),
                "Доля, %": round(len(part) / n_total * 100.0, 2),
                "Медиана obs_value": float(
                    pd.to_numeric(part[TARGET_COL], errors="coerce").median()
                ),
                "Среднее obs_value": float(
                    pd.to_numeric(part[TARGET_COL], errors="coerce").mean()
                ),
                "Отличающие признаки (|z|)": top_feats,
            }
        )
    return pd.DataFrame(rows).sort_values("Кластер").reset_index(drop=True)


def cluster_profile_directional(
    features_sample: pd.DataFrame,
    labels: np.ndarray,
    feature_cols: list[str],
    scaler: StandardScaler,
) -> pd.DataFrame:
    """Профиль кластеров с направлением отличий (выше/ниже среднего)."""
    d = features_sample.copy()
    d["_cluster"] = labels

    med = features_sample[feature_cols].astype("float64").median()
    X_base = features_sample[feature_cols].astype("float64").fillna(med).to_numpy()
    overall = pd.Series(scaler.transform(X_base).mean(axis=0), index=feature_cols)

    n_total = len(d)
    rows = []
    for cl, part in d.groupby("_cluster"):
        X_part = part[feature_cols].astype("float64").fillna(med).to_numpy()
        z_mean = pd.Series(scaler.transform(X_part).mean(axis=0), index=feature_cols)
        signed = z_mean - overall
        order = signed.abs().sort_values(ascending=False).index[:3]
        parts = []
        for name in order:
            val = float(signed[name])
            direction = "выше среднего" if val > 0 else "ниже среднего"
            parts.append(f"{name}: {direction} ({val:+.2f})")
        rows.append(
            {
                "Кластер": int(cl),
                "Записей": len(part),
                "Доля, %": round(len(part) / n_total * 100.0, 2),
                "Медиана obs_value": float(
                    pd.to_numeric(part[TARGET_COL], errors="coerce").median()
                ),
                "Среднее obs_value": float(
                    pd.to_numeric(part[TARGET_COL], errors="coerce").mean()
                ),
                "Отличающие признаки": "; ".join(parts),
            }
        )
    return pd.DataFrame(rows).sort_values("Кластер").reset_index(drop=True)


def pca_2d_plot(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    out_path: str | Path | None = None,
) -> dict:
    """PCA-рисунок (2 компоненты) с долей объяснённой дисперсии."""
    if out_path is None:
        out_path = PLOTS_DIR / "lr3_09_pca_clusters.png"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    comps = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(
        comps[:, 0], comps[:, 1], c=labels, cmap="tab10", s=6, alpha=0.6
    )
    ax.set_xlabel(f"PC1 ({var[0] * 100:.1f}% дисперсии)")
    ax.set_ylabel(f"PC2 ({var[1] * 100:.1f}% дисперсии)")
    ax.set_title("PCA: кластеры KMeans")
    legend = ax.legend(*scatter.legend_elements(), title="Кластер", loc="best")
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "chart": str(out_path),
        "explained_variance_ratio": [float(v) for v in var],
        "explained_total": float(var.sum()),
    }


def cluster_country_crosstab(
    clusters_df: pd.DataFrame,
    features_df: pd.DataFrame,
    top_n_countries: int = 8,
) -> pd.DataFrame:
    """Сопряжённость «кластер × страна» (по полной витрине)."""
    d = features_df[[KEY_COL, "site_country"]].merge(
        clusters_df[[KEY_COL, "cluster"]], on=KEY_COL, how="inner"
    )
    top_countries = d["site_country"].value_counts().head(top_n_countries).index
    d = d[d["site_country"].isin(top_countries)]
    ct = pd.crosstab(d["cluster"], d["site_country"])
    ct["Итого"] = ct.sum(axis=1)
    return ct


def print_table_8(
    table_k: pd.DataFrame,
    dbscan_row: dict,
) -> pd.DataFrame:
    """Печатает Таблицу 8: KMeans k=2..8 + строка DBSCAN."""
    rows = []
    for _, r in table_k[table_k["k"] <= K_TABLE_MAX].iterrows():
        rows.append(
            {
                "Метод": f"KMeans, k = {int(r['k'])}",
                "Кластеров": int(r["k"]),
                "Инерция": round(float(r["inertia"]), 1),
                "Силуэт": round(float(r["silhouette"]), 4),
                "Доли шума": "-",
            }
        )

    sil = dbscan_row["silhouette"]
    rows.append(
        {
            "Метод": f"DBSCAN, eps = {dbscan_row['eps']:.3f}",
            "Кластеров": int(dbscan_row["n_clusters"]),
            "Инерция": "-",
            "Силуэт": "-" if np.isnan(sil) else round(float(sil), 4),
            "Доли шума": f"{dbscan_row['noise_share'] * 100:.1f}%",
        }
    )

    t8 = pd.DataFrame(rows)
    print("\n### Таблица 8. Подбор числа кластеров")
    print(t8.to_markdown(index=False))
    return t8


def print_table_9(
    profile: pd.DataFrame,
    names: dict[int, str] | None = None,
) -> None:
    t = profile.copy()
    if names:
        t.insert(1, "Название", t["Кластер"].map(names).fillna(""))
    t["Медиана obs_value"] = t["Медиана obs_value"].round(3)
    t["Среднее obs_value"] = t["Среднее obs_value"].round(3)
    print("\n### Таблица 9. Паспорт кластеров")
    print(t.to_markdown(index=False))


def run_clustering(names: dict[int, str] | None = None) -> dict:
    """Полный цикл: выборка, масштабирование, перебор k, DBSCAN, финальная модель."""
    features = load_features()
    print(f"Витрина: {features.shape}")

    X, feature_cols = feature_matrix(features)
    print(f"Числовых признаков для кластеризации: {len(feature_cols)}")

    sample_raw = sample_rows(features, n=SAMPLE_SIZE, seed=RANDOM_STATE)
    sample = sample_raw.reset_index(drop=True)
    X_sample = X.loc[sample_raw.index].reset_index(drop=True)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sample[feature_cols].to_numpy())

    table_k = k_search(X_scaled)
    dbscan_row = dbscan_search(X_scaled)
    table_8 = print_table_8(table_k, dbscan_row)

    chosen_k = choose_k(table_k)
    print(f"\nВыбранное k = {chosen_k} (KMeans, максимум силуэта в диапазоне 2–8)")

    chart = plot_elbow_silhouette(table_k, chosen_k=chosen_k)
    print(f"Рисунок: {chart}")

    model, labels = fit_clusters(X_scaled, k=chosen_k)

    profile = cluster_profile_directional(sample, labels, feature_cols, scaler)
    print_table_9(profile, names=names)

    pca_info = pca_2d_plot(X_scaled, labels)
    print(
        "PCA: PC1=%.1f%%, PC2=%.1f%%, сумма=%.1f%%"
        % (
            pca_info["explained_variance_ratio"][0] * 100,
            pca_info["explained_variance_ratio"][1] * 100,
            pca_info["explained_total"] * 100,
        )
    )

    X_all_scaled = scaler.transform(X[feature_cols].to_numpy())
    all_labels = model.predict(X_all_scaled)
    clusters_out = pd.DataFrame(
        {
            KEY_COL: features[KEY_COL].astype("string"),
            "cluster": all_labels.astype("int32"),
        }
    )
    out_path = config.PROCESSED_DIR / "clusters.parquet"
    clusters_out.to_parquet(out_path, engine="pyarrow", index=False)
    print(f"Метки кластеров сохранены: {out_path}")

    ct = cluster_country_crosstab(clusters_out, features, top_n_countries=8)
    print("\n### Сопряжённость «кластер × страна»")
    print(ct.to_markdown())

    return {
        "k": chosen_k,
        "table_k": table_k,
        "table_8": table_8,
        "dbscan": dbscan_row,
        "profile": profile,
        "clusters_path": str(out_path),
        "chart": str(chart),
        "pca": pca_info,
        "crosstab": ct,
        "feature_cols": feature_cols,
    }


def main() -> None:
    run_clustering(names=CLUSTER_NAMES)


if __name__ == "__main__":
    main()
