import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

from .config import FEATURES


def fit_partition(frame, cfg):
    x = frame.loc[:, list(FEATURES)]
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    pca = PCA().fit(scaled)
    display_pca = PCA(n_components=2).fit(scaled)
    model = KMeans(n_clusters=cfg.n_clusters, random_state=cfg.cluster_seed,
                   n_init=cfg.n_init).fit(x)
    labels = model.predict(x)
    return {
        "model": model, "labels": labels, "scaled": scaled,
        "pca": pca, "display_pca": display_pca,
        "coordinates": display_pca.transform(scaled),
        "scaler": scaler,
    }


def cluster_sweep(scaled, cfg):
    rows = []
    for k in range(2, len(FEATURES)):
        km = KMeans(n_clusters=k, random_state=cfg.sweep_seed,
                    n_init=cfg.n_init).fit(scaled)
        gm = GaussianMixture(n_components=k, random_state=cfg.sweep_seed).fit(scaled)
        for name, model in (("KMeans", km), ("GMM", gm)):
            labels = model.predict(scaled)
            rows.append({
                "method": name, "k": k,
                "inertia": km.inertia_ if name == "KMeans" else np.nan,
                "negative_mean_log_likelihood": -gm.score(scaled) if name == "GMM" else np.nan,
                "silhouette": silhouette_score(scaled, labels),
                "davies_bouldin": davies_bouldin_score(scaled, labels),
            })
    return pd.DataFrame(rows)
