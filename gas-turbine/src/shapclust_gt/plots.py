import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.decomposition import PCA


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def partition_plots(z_train, labels, names, folder):
    pca = PCA().fit(z_train)
    coords = PCA(n_components=2).fit(z_train).transform(z_train)
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in np.unique(labels):
        m = labels == c
        ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=.5, label=f"Cluster {c} (n={m.sum()})")
    ax.set(xlabel="Principal component 1", ylabel="Principal component 2",
           title="Gas turbine training rows in PCA space, coloured by reference cluster")
    ax.legend(markerscale=2)
    save(fig, folder, "pca_clusters")
    fig, ax = plt.subplots(figsize=(7, 4))
    ratio = pca.explained_variance_ratio_
    ax.bar(np.arange(1, len(ratio) + 1), np.cumsum(ratio))
    ax.set(xlabel="Number of components", ylabel="Cumulative explained variance", ylim=(0, 1.05))
    save(fig, folder, "pca_variance")


def explanation_plots(x, values, labels, names, folder):
    import pandas as pd
    frame = pd.DataFrame(x, columns=names)
    shap.summary_plot([values[:, :, c] for c in range(values.shape[-1])], frame, plot_type="bar",
                      max_display=len(names), show=False)
    save(plt.gcf(), folder, "global_shap")
    for c in range(values.shape[-1]):
        shap.summary_plot(values[:, :, c], frame, max_display=len(names), show=False)
        plt.title(f"Cluster {c}: class-output TreeSHAP (held-out explanation rows)")
        save(plt.gcf(), folder, f"cluster_{c}_shap")


def profile_plots(x, labels, values, names, folder):
    for c in range(values.shape[-1]):
        order = np.argsort(np.abs(values[:, :, c]).mean(axis=0))[::-1][:6]
        fig, axes = plt.subplots(len(order), 1, figsize=(7, 1.5 * len(order)), constrained_layout=True)
        for ax, j in zip(np.atleast_1d(axes), order):
            ax.boxplot([x[labels == k, j] for k in np.unique(labels)],
                       tick_labels=[str(k) for k in np.unique(labels)], vert=False)
            ax.set_title(names[j], fontsize=10)
        save(fig, folder, f"cluster_{c}_feature_profiles")


def outcome_plots(outcomes, labels, folder):
    fig, axes = plt.subplots(1, outcomes.shape[1], figsize=(5 * outcomes.shape[1], 4))
    for ax, name in zip(np.atleast_1d(axes), outcomes.columns):
        ax.boxplot([outcomes[name].to_numpy()[labels == k] for k in np.unique(labels)],
                   tick_labels=[str(k) for k in np.unique(labels)], showfliers=False)
        ax.set(xlabel="Reference cluster", ylabel=name, title=f"{name} by cluster (held-out rows, not clustered)")
    save(fig, folder, "heldout_outcomes_by_cluster")


def game_plot(table, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    y = np.arange(len(table))
    axes[0].barh(y, table["exact_silhouette_game"])
    axes[0].set(title="Exact silhouette game (signed)", yticks=y, yticklabels=table["feature"])
    axes[1].barh(y, table["mean_abs_treeshap"])
    axes[1].set(title="Mean |assigned-class TreeSHAP|")
    axes[0].invert_yaxis()
    save(fig, folder, "game_vs_treeshap")
