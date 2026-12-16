import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def partition_plots(frame, partition, folder):
    coords, labels = partition["coordinates"], partition["labels"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in np.unique(labels):
        mask = labels == c
        ax.scatter(coords[mask, 0], coords[mask, 1], s=9, alpha=.55, label=f"Cluster {c}")
    ax.set(xlabel="Principal component 1", ylabel="Principal component 2",
           title="Wine clusters in PCA space")
    ax.legend()
    save(fig, folder, "pca_clusters")
    fig, ax = plt.subplots(figsize=(7, 4))
    ratio = partition["pca"].explained_variance_ratio_
    ax.bar(np.arange(1, len(ratio)+1), np.cumsum(ratio))
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance", ylim=(0, 1.05))
    save(fig, folder, "pca_variance")
    fig, ax = plt.subplots(figsize=(9, 5))
    loadings = partition["display_pca"].components_
    y = np.arange(loadings.shape[1])
    ax.barh(y-.18, loadings[0], .36, label="PC1")
    ax.barh(y+.18, loadings[1], .36, label="PC2")
    ax.set_yticks(y, frame.drop(columns="quality").columns)
    ax.legend()
    save(fig, folder, "pca_loadings")
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in np.unique(labels):
        q = frame.loc[labels == c, "quality"].value_counts(normalize=True).sort_index()
        ax.plot(q.index, q.values, marker="o", label=f"Cluster {c}")
    ax.set(xlabel="Observed quality", ylabel="Within-cluster proportion")
    ax.legend()
    save(fig, folder, "quality_distribution")


def explanation_plots(x, values, labels, folder):
    # each class output is explained across all rows.
    shap.summary_plot([values[:, :, c] for c in range(values.shape[-1])],
                      x, plot_type="bar", max_display=x.shape[1], show=False)
    save(plt.gcf(), folder, "global_shap")
    for c in range(values.shape[-1]):
        shap.summary_plot(values[:, :, c], x, max_display=x.shape[1], show=False)
        plt.title(f"Cluster {c}: class-output SHAP")
        save(plt.gcf(), folder, f"cluster_{c}_shap")
        order = np.argsort(np.abs(values[:, :, c]).mean(axis=0))[::-1][:6]
        fig, axes = plt.subplots(len(order), 1, figsize=(7, 1.5*len(order)),
                                 constrained_layout=True)
        for ax, j in zip(np.atleast_1d(axes), order):
            feature = x.columns[j]
            ax.boxplot([x.loc[labels == k, feature] for k in np.unique(labels)],
                       tick_labels=[str(k) for k in np.unique(labels)], vert=False)
            ax.set_title(feature, fontsize=10)
        save(fig, folder, f"cluster_{c}_feature_profiles")


def sweep_plots(table, folder):
    for metric in ("silhouette", "davies_bouldin", "inertia",
                   "negative_mean_log_likelihood"):
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, group in table.groupby("method"):
            valid = group.dropna(subset=[metric])
            if not valid.empty:
                ax.plot(valid["k"], valid[metric], marker="o", label=name)
        ax.set(xlabel="Number of clusters", ylabel=metric.replace("_", " "))
        ax.legend()
        save(fig, folder, f"sweep_{metric}")
