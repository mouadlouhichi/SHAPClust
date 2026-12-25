import json
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from .config import DESCRIPTIONS
from .data import load_gas_turbine, split_rows, sha256_bytes, download
from .partition import fit_design, assign, quality
from .surrogate import fit_surrogate, fidelity
from .explain import class_shap, assigned
from .game import coalition_values, shapley
from .sensitivity import run_sensitivity, fixed_label_stability, global_rank
from .comparison import run_comparison


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def run(cfg, log=print):
    t0 = time.time()
    out = Path(cfg.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    if cfg.download:
        log(f"Downloaded: {download(cfg.data_dir)}")
    frame, files = load_gas_turbine(cfg.data_dir, cfg.years)
    names = list(cfg.features)
    x_all = frame[names].to_numpy(dtype=float)
    train, test = split_rows(len(frame), cfg, frame["year"].to_numpy())
    xtr, xte = x_all[train], x_all[test]
    log(f"{len(frame)} rows ({cfg.split} split: {len(train)} train / {len(test)} test), {len(names)} clustering features")
    report = {"config": asdict(cfg), "features": names, "files": files, "n_rows": len(frame),
              "n_train": len(train), "n_test": len(test)}
    with threadpool_limits(limits=cfg.threads):
        # Reference partition: k=3, no PCA, 400 training rows (shared with the exact game)
        ref = fit_design(xtr, cfg, cfg.n_clusters, False, cfg.fit_rows, cfg.kmeans_seed)
        ytr, yte = assign(ref, xtr), assign(ref, xte)
        sur = fit_surrogate(xtr, ytr, cfg)
        fid = fidelity(sur, xte, yte, cfg.n_clusters)
        report["reference"] = {"fit_rows": int(len(ref["fit_index"])), "train_counts": np.bincount(ytr, minlength=cfg.n_clusters).tolist(),
                               "test_counts": np.bincount(yte, minlength=cfg.n_clusters).tolist(),
                               "fidelity": fid}
        log(f"Reference surrogate fidelity: {fid['correct']}/{fid['n']}, macro-F1 {fid['macro_f1']:.4f}")
        conf = pd.DataFrame(fid["confusion"], index=[f"K-Means {c}" for c in range(cfg.n_clusters)],
                            columns=[f"pred {c}" for c in range(cfg.n_clusters)])
        per = pd.DataFrame(fid["per_class"]).set_index("cluster")
        pd.concat([conf.reset_index(drop=True), per.reset_index(drop=True)], axis=1).rename(
            index=lambda c: f"Cluster {c}").to_csv(tables / "table_3_5_fidelity.csv")

        # Chronological check of the same reference design (time-series robustness)
        if cfg.split == "random":
            cut = int(round((1 - cfg.test_size) * len(frame)))
            c_tr, c_te = x_all[:cut], x_all[cut:]
            cref = fit_design(c_tr, cfg, cfg.n_clusters, False, cfg.fit_rows, cfg.kmeans_seed)
            cy_tr, cy_te = assign(cref, c_tr), assign(cref, c_te)
            report["chronological_check"] = fidelity(fit_surrogate(c_tr, cy_tr, cfg), c_te, cy_te, cfg.n_clusters)
            report["chronological_check"]["test_counts"] = np.bincount(cy_te, minlength=cfg.n_clusters).tolist()

        # Held-out explanation rows and TreeSHAP (Tables 3.2, 3.3)
        rng = np.random.default_rng(cfg.explain_seed)
        explain_idx = np.sort(rng.choice(len(xte), min(cfg.explain_rows, len(xte)), replace=False))
        xe, ye = xte[explain_idx], yte[explain_idx]
        values, base, add_err = class_shap(sur, xe)
        a = assigned(values, ye)
        mean_abs = np.abs(a).mean(axis=0)

        # Exact silhouette game on the reference fitting rows (a fixed subset if there are more than game_max_rows)
        game_index = ref["fit_index"]
        if len(game_index) > cfg.game_max_rows:
            game_index = np.sort(np.random.default_rng(cfg.kmeans_seed).choice(game_index, cfg.game_max_rows, replace=False))
        z_game = ref["transform"](xtr[game_index])
        v = coalition_values(z_game, cfg, cfg.n_clusters)
        phi = shapley(v, len(names))
        full = v[-1]
        report["exact_game"] = {"players": len(names), "coalitions": 2 ** len(names), "rows": int(len(game_index)), "v_N": float(full),
                                "efficiency_error": float(abs(phi.sum() - full)),
                                "spearman_with_treeshap": float(spearmanr(phi, mean_abs).statistic)}
        report["treeshap"] = {"explain_rows": int(len(xe)), "max_additivity_error": add_err}
        t32 = pd.DataFrame({"feature": names, "description": [DESCRIPTIONS[n] for n in names],
                            "exact_silhouette_game": phi, "mean_abs_treeshap": mean_abs}
                           ).sort_values("mean_abs_treeshap", ascending=False)
        t32.to_csv(tables / "table_3_2_game_vs_treeshap.csv", index=False)
        log(f"Exact game: v(N)={full:.4f}, efficiency error {report['exact_game']['efficiency_error']:.2e}")

        order = t32["feature"].tolist()
        t33 = pd.DataFrame(index=order)
        for c in range(cfg.n_clusters):
            m = ye == c
            t33[f"C{c} (n={m.sum()})"] = pd.Series(np.abs(a[m]).mean(axis=0) if m.any() else np.nan, index=names)
        local = 0
        t33[f"Signed local row {explain_idx[local]} (C{ye[local]})"] = pd.Series(a[local], index=names)
        t33.index.name = "feature"
        t33.to_csv(tables / "table_3_3_cluster_and_local.csv")
        report["local_example"] = {"test_position": int(explain_idx[local]),
                                   "source_row": int(test[explain_idx[local]]), "cluster": int(ye[local]),
                                   "sum_of_credits": float(a[local].sum())}

        # Sensitivity and stability (Table 3.6)
        log("Sensitivity: 8 designs x 9 fits ...")
        sens, n_fits = run_sensitivity(xtr, xte, explain_idx, cfg)
        pd.DataFrame(sens).to_csv(tables / "table_3_6_sensitivity.csv", index=False)
        ref_rank = global_rank(sur, xe, ye)
        report["sensitivity"] = {"fits": n_fits,
                                 "fixed_label_rank_rho": fixed_label_stability(xtr, ytr, xte, yte, explain_idx, ref_rank, cfg)}
        sel = pd.DataFrame([{k: r[k] for k in ("k", "pca", "fit_rows", "heldout_silhouette", "heldout_davies_bouldin")}
                            for r in sens])
        sel.to_csv(tables / "cluster_selection_heldout.csv", index=False)

        # Matched TreeSHAP / LIME / random comparison (Table 3.7)
        log("TreeSHAP vs LIME vs random ...")
        comp, comp_summary, probes = run_comparison(sur, xtr, xte, yte, names, cfg)
        pd.DataFrame(comp).to_csv(tables / "table_3_7_comparison.csv", index=False)
        report["comparison"] = comp_summary

        # Held-out outcomes (CO, NOx) per cluster: the analogue of quality per cluster
        if cfg.hold_out:
            outcomes = frame.iloc[test][list(cfg.hold_out)].reset_index(drop=True)
            desc = outcomes.assign(cluster=yte).groupby("cluster").describe().round(3)
            desc.to_csv(tables / "heldout_outcomes_by_cluster.csv")
        # Cluster profiles in original units (medians on training rows)
        prof = pd.DataFrame(xtr, columns=names).assign(cluster=ytr).groupby("cluster").median().T
        prof.to_csv(tables / "cluster_medians_train.csv")

        if cfg.plots:
            from . import plots
            plots.partition_plots(ref["transform"](xtr), ytr, names, figures)
            plots.explanation_plots(xe, values, ye, names, figures)
            plots.profile_plots(xtr, ytr, values, names, figures)
            plots.game_plot(t32, figures)
            if cfg.hold_out:
                plots.outcome_plots(frame.iloc[test][list(cfg.hold_out)], yte, figures)

    report["versions"] = {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm", "shap",
                                                  "lime", "scipy", "matplotlib")}
    report["runtime_seconds"] = round(time.time() - t0, 2)
    report["artifact_hashes"] = {str(p.relative_to(out)): sha256_bytes(p.read_bytes())
                                 for p in sorted(out.rglob("*")) if p.is_file()}
    _json(out / "manifest.json", report)
    (out / "SUMMARY.md").write_text(summary_markdown(report, t32, t33, sens, comp, cfg))
    log(f"Done in {report['runtime_seconds']} s. Results: {out.resolve()}")
    return report


def _fmt(x, nd=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def summary_markdown(r, t32, t33, sens, comp, cfg):
    f = r["reference"]["fidelity"]
    g = r["exact_game"]
    lines = [f"# SHAPClust-GT results ({cfg.split} split, years {list(cfg.years)})", "",
             f"Rows: {r['n_rows']} ({r['n_train']} train / {r['n_test']} test); clustering features: {', '.join(r['features'])}.",
             f"Reference K-Means: k = {cfg.n_clusters}, fitted on {r['reference']['fit_rows']} training rows; "
             f"cluster sizes train {r['reference']['train_counts']}, test {r['reference']['test_counts']}.", "",
             "## Table 3.5: surrogate fidelity on held-out cluster labels", "",
             f"Correct: {f['correct']}/{f['n']}, accuracy {_fmt(f['accuracy'])}, macro-F1 {_fmt(f['macro_f1'])}.", "",
             "| Cluster | " + " | ".join(f"pred {c}" for c in range(cfg.n_clusters)) + " | Precision | Recall | F1 | Support |",
             "|" + "---|" * (cfg.n_clusters + 5)]
    for c, row in enumerate(f["confusion"]):
        pc = f["per_class"][c]
        lines.append(f"| {c} | " + " | ".join(map(str, row)) +
                     f" | {_fmt(pc['precision'])} | {_fmt(pc['recall'])} | {_fmt(pc['f1'])} | {pc['support']} |")
    if "chronological_check" in r:
        ch = r["chronological_check"]
        lines += ["", f"Chronological check (last {int(cfg.test_size*100)}% of hours held out): {ch['correct']}/{ch['n']}, "
                  f"macro-F1 {_fmt(ch['macro_f1'])}, test rows per cluster {ch['test_counts']}."]
    lines += ["", "## Table 3.2: exact silhouette game and mean absolute assigned-class TreeSHAP", "",
              f"v(N) = {_fmt(g['v_N'])}; efficiency error {g['efficiency_error']:.2e}; {g['coalitions']} coalitions on {g['rows']} rows; "
              f"TreeSHAP max additivity error {r['treeshap']['max_additivity_error']:.2e} on {r['treeshap']['explain_rows']} rows; "
              f"Spearman between rankings {_fmt(g['spearman_with_treeshap'])}.", "",
              "| Feature | Exact silhouette game | Mean abs TreeSHAP |", "|---|---|---|"]
    lines += [f"| {row.feature} | {row.exact_silhouette_game:+.5f} | {row.mean_abs_treeshap:.5f} |" for row in t32.itertuples()]
    lines += ["", "## Table 3.3: mean absolute assigned-class TreeSHAP by cluster and one signed local explanation", "",
              "| Feature | " + " | ".join(t33.columns) + " |", "|" + "---|" * (len(t33.columns) + 1)]
    lines += [f"| {i} | " + " | ".join(f"{v:+.4f}" if "Signed" in c else f"{v:.4f}" for c, v in row.items()) + " |"
              for i, row in t33.iterrows()]
    lines += ["", f"Local example: sum of credits {r['local_example']['sum_of_credits']:.6f} raw-margin units above the baseline.",
              "", "## Table 3.6: sensitivity (mean over 4 bootstrap refits)", "",
              "| k | PCA | Fit rows | Held-out silhouette | Held-out DB | ARI | Rank rho | Ref. F1 |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {s['k']} | {s['pca']} | {s['fit_rows']} | {_fmt(s['heldout_silhouette'])} | {_fmt(s['heldout_davies_bouldin'])} | "
              f"{_fmt(s['bootstrap_mean_ari'])} | {_fmt(s['bootstrap_mean_rank_rho'])} | {_fmt(s['reference_macro_f1'])} |" for s in sens]
    fl = r["sensitivity"]["fixed_label_rank_rho"]
    lines += ["", f"{r['sensitivity']['fits']} clustering fits. Fixed-partition surrogate bootstrap rank correlations: "
              f"{min(fl):.4f}–{max(fl):.4f} over seeds {list(cfg.fixed_label_seeds)}.",
              "", "## Table 3.7: paired TreeSHAP minus comparator effects, 95% percentile intervals", "",
              "| Comparator | Metric | Difference | 95% interval |", "|---|---|---|---|"]
    lines += [f"| {c['comparator']} | {c['metric']} | {c['difference']:.4f} | [{c['ci_low']:.4f}, {c['ci_high']:.4f}] |" for c in comp]
    cs = r["comparison"]
    lines += ["", f"Features for 90% attribution mass: TreeSHAP {cs['mean_features_for_90pct_mass']['TreeSHAP']:.2f}, "
              f"LIME {cs['mean_features_for_90pct_mass']['LIME']:.2f}. Mean rank agreement {cs['mean_rank_agreement_spearman']:.4f}; "
              f"top-3 overlap {100*cs['top3_overlap']:.2f}%.", ""]
    return "\n".join(lines)
