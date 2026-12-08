"""Week 3 Mini Project 3: Iris Flower Clustering using K-Means and PCA."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load the Iris dataset provided by scikit-learn.
    iris = load_iris(as_frame=True)
    X = iris.data
    true_labels = iris.target
    species_names = iris.target_names

    print("Iris dataset preview:")
    print(X.head())
    print(f"\nDataset shape: {X.shape}")
    print("\nTrue species counts:")
    print(pd.Series(true_labels).map(
        {i: name for i, name in enumerate(species_names)}
    ).value_counts())

    # Scale all four features before distance-based clustering and PCA.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Required K-Means model with k=3.
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    predicted_clusters = kmeans.fit_predict(X_scaled)

    print("\nK-Means cluster centers (standardized feature space):")
    centers = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=X.columns,
        index=[f"Cluster {i}" for i in range(3)],
    )
    print(centers.round(3))

    # Compare unsupervised cluster IDs with known species labels.
    comparison = pd.crosstab(
        pd.Series(predicted_clusters, name="Predicted Cluster"),
        pd.Series(
            [species_names[i] for i in true_labels],
            name="True Iris Species",
        ),
    )
    print("\nPredicted clusters vs true species:")
    print(comparison)
    comparison.to_csv(OUTPUT_DIR / "cluster_vs_species.csv")

    ari = adjusted_rand_score(true_labels, predicted_clusters)
    silhouette = silhouette_score(X_scaled, predicted_clusters)
    print(f"\nAdjusted Rand Index (comparison with true labels): {ari:.4f}")
    print(f"Silhouette score: {silhouette:.4f}")

    # PCA reduces the four standardized features to two dimensions.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    variance = pca.explained_variance_ratio_
    cumulative = variance.cumsum()

    variance_text = (
        "PCA explained variance ratio\n"
        f"PC1: {variance[0]:.6f}\n"
        f"PC2: {variance[1]:.6f}\n"
        f"Total explained variance by 2 components: {cumulative[-1]:.6f}\n"
    )
    print("\n" + variance_text)
    (OUTPUT_DIR / "pca_explained_variance.txt").write_text(
        variance_text, encoding="utf-8"
    )

    # Plot predicted K-Means clusters in 2D PCA space.
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        X_pca[:, 0], X_pca[:, 1],
        c=predicted_clusters, cmap="viridis",
        s=55, alpha=0.85, edgecolors="black", linewidths=0.3,
    )
    ax.set_title("Iris K-Means Clusters (PCA 2D Projection)")
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% variance)")
    legend = ax.legend(
        *scatter.legend_elements(), title="Predicted cluster"
    )
    ax.add_artist(legend)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "kmeans_clusters.png", dpi=160)
    plt.close(fig)

    # Plot true species labels for visual comparison.
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, species in enumerate(species_names):
        mask = true_labels.to_numpy() == label
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=species, s=55, alpha=0.85,
            edgecolors="black", linewidths=0.3,
        )
    ax.set_title("True Iris Species (PCA 2D Projection)")
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% variance)")
    ax.legend(title="True species")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "true_iris_species.png", dpi=160)
    plt.close(fig)

    # Save a complete preprocessing + clustering pipeline for reuse.
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=10)),
    ])
    pipeline.fit(X)
    pipeline_path = MODEL_DIR / "iris_kmeans_pipeline.joblib"
    pca_path = MODEL_DIR / "iris_pca.joblib"
    joblib.dump(pipeline, pipeline_path)
    joblib.dump(pca, pca_path)

    # Demonstrate loading the saved pipeline and predicting a sample.
    loaded_pipeline = joblib.load(pipeline_path)
    sample_cluster = loaded_pipeline.predict(X.iloc[[0]])[0]
    print(f"\nReloaded model prediction for first flower: Cluster {sample_cluster}")
    print(f"Saved K-Means pipeline: {pipeline_path}")
    print(f"Saved PCA model: {pca_path}")
    print(f"\nPlots and reports saved in: {OUTPUT_DIR}")
    print("Week 3 Iris clustering project completed successfully.")


if __name__ == "__main__":
    main()
