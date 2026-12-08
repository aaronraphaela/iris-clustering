# Week 3 – Iris Flower Clustering Project

**Internship topic:** Unsupervised Learning + Model Evaluation  
**Mini Project 3:** Iris Flower Clustering Project

This repository implements the Week 3 assignment and practice questions from the supplied course PDFs.

## Assignment and practice requirements covered

- Apply K-Means clustering to the Iris dataset using `k=3`.
- Print the K-Means cluster centers.
- Visualize clusters with Matplotlib.
- Compare predicted clusters with the true Iris species labels.
- Apply PCA to reduce the feature data to 2 dimensions.
- Print the explained variance ratio.
- Scale features before clustering and PCA.
- Save and load fitted models using Joblib.

## Project structure

```text
week3-iris-clustering/
├── models/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── src/
│   └── iris_clustering.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.9 or newer
- Internet is not required to download the dataset at runtime: the script uses the Iris dataset bundled with scikit-learn.

## 2. Install

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS / Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Run the project

From the repository root:

```bash
python src/iris_clustering.py
```

The script loads the Iris dataset, standardizes its four numeric features, fits K-Means with three clusters, performs PCA to two components, prints cluster centers and explained variance, compares clusters with the known species labels, and saves plots and model files.

## 4. Generated outputs

After a successful run:

- `outputs/kmeans_clusters.png` – K-Means clusters in the first two PCA dimensions.
- `outputs/true_iris_species.png` – True Iris species in the same PCA projection.
- `outputs/cluster_vs_species.csv` – Cross-tabulation of predicted cluster IDs and true species.
- `outputs/pca_explained_variance.txt` – Explained variance ratio and cumulative variance.
- `models/iris_kmeans_pipeline.joblib` – Saved scaler + K-Means pipeline.
- `models/iris_pca.joblib` – Saved PCA model.

The script also reloads the saved pipeline and demonstrates a prediction to verify model persistence.

## 5. Understanding the results

K-Means cluster numbers (0, 1, 2) are arbitrary identifiers. For example, cluster `0` does not inherently mean Setosa. Use the cross-tabulation in `cluster_vs_species.csv` to compare clusters with the actual species.

PCA is used to project the four scaled input features into two dimensions for visualization. The explained variance ratio indicates how much of the original feature variance is represented by each principal component.

Because K-Means is unsupervised, true species labels are used only for comparison after clustering; they are not used to fit the clustering model.

## 6. Upload to GitHub

1. Create a repository, for example `week3-iris-clustering`.
2. Extract this ZIP file.
3. Open a terminal in the extracted folder.
4. Run:

```bash
git init
git add .
git commit -m "Add Week 3 Iris clustering project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/week3-iris-clustering.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use the repository URL you created.

You can also upload the extracted files through GitHub's **Add file → Upload files** option.

## 7. Before submitting

- Install dependencies.
- Run `python src/iris_clustering.py`.
- Check that the two plots, comparison CSV, explained-variance text file, and model files are generated.
- Review the output files.
- Push your project to GitHub.
- Submit the repository URL in the Skill Nexis Week 3 assignment box.
