"""Eight clustering designs x (reference + 4 initialisation seeds + 4 bootstrap refits) = 72 fits (Table 3.6)."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from .partition import fit_design, assign, quality
from .surrogate import fit_surrogate, fidelity
from .explain import class_shap, assigned


def global_rank(model, x, labels):
    """Mean absolute assigned-class TreeSHAP over rows whose label is a class of the model."""
    classes = list(model.classes_)
    keep = np.isin(labels, classes)
    idx = np.searchsorted(classes, labels[keep])
    values, _, _ = class_shap(model, x[keep])
    return np.abs(assigned(values, idx)).mean(axis=0)


def designs(cfg, n_train):
    out = []
    for k in (2, 3):
        for use_pca in (False, True):
            for rows in (cfg.design_small_rows, n_train):
                out.append((k, use_pca, rows))
    return out


def run_sensitivity(xtr, xte, explain_idx, cfg):
    n_train = len(xtr)
    rows_out, fits = [], 0
    for k, use_pca, fit_rows in designs(cfg, n_train):
        ref = fit_design(xtr, cfg, k, use_pca, fit_rows, cfg.kmeans_seed)
        ytr, yte = assign(ref, xtr), assign(ref, xte)
        fits += 1
        sil, db = quality(ref, xte, yte)
        sur = fit_surrogate(xtr, ytr, cfg)
        fid = fidelity(sur, xte, yte, k)
        ref_rank = global_rank(sur, xte[explain_idx], yte[explain_idx])
        init_ari = []
        for s in cfg.sensitivity_seeds:
            alt = fit_design(xtr, cfg, k, use_pca, fit_rows, s, fit_index=ref["fit_index"])
            init_ari.append(float(adjusted_rand_score(yte, assign(alt, xte))))
            fits += 1
        boot_ari, boot_rho = [], []
        for s in cfg.sensitivity_seeds:
            idx = np.random.default_rng(s).choice(n_train, n_train, replace=True)
            xb = xtr[idx]
            design_b = fit_design(xb, cfg, k, use_pca, fit_rows, s)
            yb, yte_b = assign(design_b, xb), assign(design_b, xte)
            boot_ari.append(float(adjusted_rand_score(yte, yte_b)))
            sur_b = fit_surrogate(xb, yb, cfg, seed=s)
            rank_b = global_rank(sur_b, xte[explain_idx], yte_b[explain_idx])
            boot_rho.append(float(spearmanr(ref_rank, rank_b).statistic))
            fits += 1
        rows_out.append({
            "k": k, "pca": "yes" if use_pca else "no", "fit_rows": int(min(fit_rows, n_train)),
            "pca_components": int(ref["pca"].n_components_) if use_pca else None,
            "heldout_silhouette": sil, "heldout_davies_bouldin": db,
            "bootstrap_mean_ari": float(np.mean(boot_ari)), "bootstrap_mean_rank_rho": float(np.mean(boot_rho)),
            "reference_macro_f1": fid["macro_f1"], "reference_correct": f'{fid["correct"]}/{fid["n"]}',
            "min_ari_all_refits": float(min(init_ari + boot_ari)),
            "init_seed_ari": init_ari, "bootstrap_ari": boot_ari, "bootstrap_rank_rho": boot_rho,
        })
    return rows_out, fits


def fixed_label_stability(xtr, ytr, xte, yte, explain_idx, ref_rank, cfg):
    """Surrogate refits on bootstrap samples of the fixed reference training labels (seeds 42-46)."""
    rhos = []
    for s in cfg.fixed_label_seeds:
        idx = np.random.default_rng(s).choice(len(xtr), len(xtr), replace=True)
        sur = fit_surrogate(xtr[idx], ytr[idx], cfg, seed=s)
        rhos.append(float(spearmanr(ref_rank, global_rank(sur, xte[explain_idx], yte[explain_idx])).statistic))
    return rhos
