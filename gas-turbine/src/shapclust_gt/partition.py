import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler


def kmeans(cfg, k, seed):
    return KMeans(n_clusters=k, init="k-means++", n_init=cfg.kmeans_n_init,
                  max_iter=cfg.kmeans_max_iter, random_state=seed)


def fit_design(x_train, cfg, k, use_pca, fit_rows, seed, fit_index=None):
    """Training-only scaling (and PCA), then K-Means on fit_rows training rows.

    Returns a dict with a transform() for new rows and the fitted model.
    """
    scaler = StandardScaler().fit(x_train)
    z = scaler.transform(x_train)
    pca = None
    if use_pca:
        pca = PCA(n_components=cfg.pca_variance, svd_solver="full").fit(z)
        z = pca.transform(z)
    if fit_index is None:
        if fit_rows is None or fit_rows >= len(z):
            fit_index = np.arange(len(z))
        else:
            fit_index = np.sort(np.random.default_rng(seed).choice(len(z), fit_rows, replace=False))
    model = kmeans(cfg, k, seed).fit(z[fit_index])

    def transform(x):
        out = scaler.transform(x)
        return pca.transform(out) if pca is not None else out

    return {"scaler": scaler, "pca": pca, "model": model, "fit_index": fit_index,
            "transform": transform, "k": k, "use_pca": use_pca}


def assign(design, x):
    return design["model"].predict(design["transform"](x))


def quality(design, x, labels, sample=4000, seed=0):
    z = design["transform"](x)
    if len(np.unique(labels)) < 2:
        return np.nan, np.nan
    size = min(sample, len(z))
    return (float(silhouette_score(z, labels, sample_size=size, random_state=seed)),
            float(davies_bouldin_score(z, labels)))
