"""Exact Shapley allocation of the silhouette coalition game (Chapter 3, Eq. 3.8 with h = v)."""
from itertools import combinations
from math import factorial

import numpy as np
from sklearn.metrics import silhouette_score

from .partition import kmeans


def coalition_values(z, cfg, k):
    """v(S) for every coalition S (bit mask): silhouette of K-Means refitted on columns S; v(empty) = 0."""
    d = z.shape[1]
    values = np.zeros(2 ** d)
    for mask in range(1, 2 ** d):
        cols = [j for j in range(d) if mask >> j & 1]
        labels = kmeans(cfg, k, cfg.kmeans_seed).fit_predict(z[:, cols])
        values[mask] = silhouette_score(z[:, cols], labels) if len(np.unique(labels)) > 1 else 0.0
    return values


def shapley(values, d):
    weights = [factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)]
    phi = np.zeros(d)
    for i in range(d):
        others = [j for j in range(d) if j != i]
        for size in range(d):
            for subset in combinations(others, size):
                mask = sum(1 << j for j in subset)
                phi[i] += weights[size] * (values[mask | 1 << i] - values[mask])
    return phi
