import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

from .config import ROW_SHA256, JOURNAL_LABEL_SHA256, FEATURES
from .data import load_wine, row_fingerprint, sha256_bytes, surrogate_features
from .clustering import fit_partition, cluster_sweep
from .surrogate import fit_surrogate
from .explain import class_attributions, feature_rankings


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def run(cfg):
    if cfg.mode not in ("journal", "eleven", "both") or cfg.threads < 1:
        raise ValueError("Invalid mode or thread budget.")
    out = Path(cfg.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    frame = load_wine(cfg.data)
    if cfg.plots:
        from . import plots
    with threadpool_limits(limits=cfg.threads):
        partition = fit_partition(frame, cfg)
        labels = partition["labels"]
        label_hash = sha256_bytes(labels.astype(np.uint8).tobytes())
        rows_hash = row_fingerprint(frame)
        coords = partition["coordinates"]
        pd.DataFrame({"row": np.arange(len(frame)), "cluster": labels,
                      "pca1": coords[:, 0], "pca2": coords[:, 1],
                      "quality": frame["quality"]}).to_csv(out/"assignments.csv", index=False)
        np.savez_compressed(out/"partition.npz", centroids=partition["model"].cluster_centers_,
                            scaler_mean=partition["scaler"].mean_, scaler_scale=partition["scaler"].scale_,
                            pca_components=partition["display_pca"].components_,
                            pca_mean=partition["display_pca"].mean_)
        report = {
            "config": asdict(cfg), "n_rows": len(frame), "clustering_features": list(FEATURES),
            "dataset_sha256": sha256_bytes(Path(cfg.data).read_bytes()),
            "row_fingerprint": rows_hash, "label_sha256": label_hash,
            "cluster_counts": np.bincount(labels, minlength=cfg.n_clusters).tolist(),
            "journal_reference_labels_match": label_hash == JOURNAL_LABEL_SHA256 if rows_hash == ROW_SHA256 else None,
            "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "lightgbm", "shap", "matplotlib")},
            "surrogates": {},
        }
        if cfg.plots:
            plots.partition_plots(frame, partition, out/"figures")
        if cfg.sweep:
            sweep = cluster_sweep(partition["scaled"], cfg)
            sweep.to_csv(out/"cluster_sweep.csv", index=False)
            if cfg.plots:
                plots.sweep_plots(sweep, out/"figures")
        for mode in ("journal", "eleven") if cfg.mode == "both" else (cfg.mode,):
            dest = out/mode
            dest.mkdir()
            x = surrogate_features(frame, mode == "journal")
            model = fit_surrogate(x, labels, cfg)
            pred = model.predict(x)
            values, base, error = class_attributions(model, x)
            ranks = feature_rankings(values, x.columns)
            ranks.to_csv(dest/"feature_rankings.csv", index_label="feature")
            np.savez_compressed(dest/"attributions.npz", values=values, base_values=base,
                                features=np.array(x.columns, dtype=str), classes=model.classes_)
            np.save(dest/"probabilities.npy", model.predict_proba(x), allow_pickle=False)
            model.booster_.save_model(str(dest/"lightgbm.txt"))
            report["surrogates"][mode] = {
                "features": list(x.columns),
                "in_sample_accuracy": float(accuracy_score(labels, pred)),
                "in_sample_macro_f1": float(f1_score(labels, pred, average="macro")),
                "max_raw_margin_additivity_error": error,
                "dominant_feature_by_class": {
                    str(c): str(ranks[f"class_{c}"].idxmax()) for c in model.classes_
                },
            }
            if cfg.plots:
                plots.explanation_plots(x, values, labels, dest/"figures")
        report["artifact_hashes"] = {str(p.relative_to(out)): sha256_bytes(p.read_bytes())
                                      for p in sorted(out.rglob("*")) if p.is_file()}
        write_json(out/"manifest.json", report)
    return report
