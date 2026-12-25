import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix


def fit_surrogate(x, labels, cfg, seed=None):
    # Multiclass objective also for k = 2, so every design has one raw margin per cluster.
    model = LGBMClassifier(
        objective="multiclass", num_class=len(np.unique(labels)), n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves, max_depth=-1, subsample=1.0, colsample_bytree=1.0,
        random_state=cfg.surrogate_seed if seed is None else seed, n_jobs=cfg.threads,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )
    model.fit(x, labels)
    return model


def fidelity(model, x, labels, n_classes):
    pred = model.predict(x)
    p, r, f, s = precision_recall_fscore_support(labels, pred, labels=np.arange(n_classes), average=None, zero_division=0)
    return {
        "correct": int((pred == labels).sum()), "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", labels=np.arange(n_classes), zero_division=0)),
        "per_class": [{"cluster": c, "precision": float(p[c]), "recall": float(r[c]), "f1": float(f[c]),
                       "support": int(s[c])} for c in range(n_classes)],
        "confusion": confusion_matrix(labels, pred, labels=np.arange(n_classes)).tolist(),
    }
