"""Matched TreeSHAP / LIME / random-order perturbation comparison (Table 3.7)."""
import numpy as np
from scipy.stats import spearmanr
from lime.lime_tabular import LimeTabularExplainer

from .explain import class_shap, assigned, raw_margin


def lime_attributions(model, x_train, x_probe, labels, names, cfg):
    explainer = LimeTabularExplainer(x_train, mode="regression", feature_names=list(names),
                                     random_state=cfg.lime_seed)
    d = x_probe.shape[1]
    out = np.zeros_like(x_probe, dtype=float)
    for i, (row, label) in enumerate(zip(x_probe, labels)):
        fn = lambda z, c=label: np.asarray(model.predict(z, raw_score=True))[:, c]
        exp = explainer.explain_instance(row, fn, num_features=d, num_samples=cfg.lime_samples)
        for j, w in next(iter(exp.local_exp.values())):
            out[i, j] = w
    return out


def _effects(model, x, labels, baseline, orders, top):
    """Deletion drop and insertion gain of the assigned-class raw margin for the top features of each order."""
    n = len(x)
    chosen = orders[:, :top]
    deleted, inserted = x.copy(), np.broadcast_to(baseline, x.shape).copy()
    rows = np.repeat(np.arange(n), top)
    deleted[rows, chosen.ravel()] = baseline[chosen.ravel()]
    inserted[rows, chosen.ravel()] = x[rows, chosen.ravel()]
    f_x = raw_margin(model, x, labels)
    f_base = raw_margin(model, np.broadcast_to(baseline, x.shape).copy(), labels)
    return f_x - raw_margin(model, deleted, labels), raw_margin(model, inserted, labels) - f_base


def _order(attr):
    return np.argsort(-np.abs(attr), axis=1, kind="stable")


def _mass_count(attr, mass):
    a = np.sort(np.abs(attr), axis=1)[:, ::-1]
    share = np.cumsum(a, axis=1) / np.maximum(a.sum(axis=1, keepdims=True), 1e-300)
    return (share < mass - 1e-12).sum(axis=1) + 1


def _ci(diff, rng, n_boot):
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_comparison(model, x_train, x_test, labels_test, names, cfg):
    rng = np.random.default_rng(cfg.probe_seed)
    probes = np.sort(rng.choice(len(x_test), min(cfg.probe_rows, len(x_test)), replace=False))
    x, labels = x_test[probes], labels_test[probes]
    classes = list(model.classes_)
    cls = np.searchsorted(classes, labels)
    baseline = np.median(x_train, axis=0)
    values, _, additivity = class_shap(model, x)
    tree = assigned(values, cls)
    lime = lime_attributions(model, x_train, x, cls, names, cfg)
    d = x.shape[1]
    del_tree, ins_tree = _effects(model, x, cls, baseline, _order(tree), cfg.top_features)
    del_lime, ins_lime = _effects(model, x, cls, baseline, _order(lime), cfg.top_features)
    rand_del, rand_ins = np.zeros(len(x)), np.zeros(len(x))
    for _ in range(cfg.random_orders):
        orders = np.argsort(rng.random((len(x), d)), axis=1)
        a, b = _effects(model, x, cls, baseline, orders, cfg.top_features)
        rand_del += a / cfg.random_orders
        rand_ins += b / cfg.random_orders
    k_tree, k_lime = _mass_count(tree, cfg.attribution_mass), _mass_count(lime, cfg.attribution_mass)
    boot = np.random.default_rng(cfg.probe_seed)
    rows = []
    for comp, metric, diff in (
            ("Random", "Deletion", del_tree - rand_del), ("Random", "Insertion", ins_tree - rand_ins),
            ("LIME", "Deletion", del_tree - del_lime), ("LIME", "Insertion", ins_tree - ins_lime),
            ("LIME", "Compactness", (k_tree - k_lime).astype(float))):
        mean, lo, hi = _ci(diff, boot, cfg.bootstrap_resamples)
        rows.append({"comparator": comp, "metric": metric, "difference": mean, "ci_low": lo, "ci_high": hi})
    rho = [spearmanr(np.abs(t), np.abs(l)).statistic for t, l in zip(tree, lime)]
    top_t, top_l = _order(tree)[:, :cfg.top_features], _order(lime)[:, :cfg.top_features]
    overlap = [len(set(a) & set(b)) / cfg.top_features for a, b in zip(top_t, top_l)]
    summary = {
        "probe_rows": int(len(x)), "treeshap_additivity_error": additivity,
        "mean_features_for_90pct_mass": {"TreeSHAP": float(k_tree.mean()), "LIME": float(k_lime.mean())},
        "mean_rank_agreement_spearman": float(np.nanmean(rho)), "top3_overlap": float(np.mean(overlap)),
        "mean_effects": {"TreeSHAP": {"deletion": float(del_tree.mean()), "insertion": float(ins_tree.mean())},
                         "LIME": {"deletion": float(del_lime.mean()), "insertion": float(ins_lime.mean())},
                         "Random": {"deletion": float(rand_del.mean()), "insertion": float(rand_ins.mean())}},
    }
    return rows, summary, probes
