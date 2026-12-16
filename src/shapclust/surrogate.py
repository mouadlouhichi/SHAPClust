from lightgbm import LGBMClassifier
import numpy as np


def fit_surrogate(x, labels, cfg):
    model = LGBMClassifier(
        objective="multiclass", is_unbalance=True,
        random_state=cfg.surrogate_seed, n_jobs=cfg.threads,
        n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves, verbosity=-1,
    )
    model.fit(x, labels)
    if not np.array_equal(model.classes_, np.arange(cfg.n_clusters)):
        raise RuntimeError("Unexpected class order or empty cluster.")
    return model
