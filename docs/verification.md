# Verified execution


The Python sources and tests used for this verification match the recorded implementation. The ordered numeric row fingerprint matches the bundled official Wine Quality subset.

Environment: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, LightGBM 4.6.0, SHAP 0.50.0, Matplotlib 3.10.8, two CPU threads.

Commands:
```bash
python -m pytest -q
python run.py --mode both --sweep --output outputs/full
```

| Check | Result |
|---|---|
| Automated tests | 3/3 passed |
| Dataset fingerprint | Exact match |
| Saved journal cluster labels | 4,898/4,898 exact agreement |
| Cluster counts in ID order | 1,126 / 1,796 / 1,976 |
| Cluster-count sweep | 18 evaluations |
| Figure exports | 22 PNG and 22 PDF |
| Journal surrogate in-sample macro-F1 | 1.0000 |
| Eleven-feature surrogate in-sample macro-F1 | 1.0000 |
| Journal maximum raw-margin additivity error | 4.6185e-14 |
| Eleven-feature maximum raw-margin additivity error | 4.5297e-14 |

Total sulfur dioxide has the largest mean absolute TreeSHAP value for each class output in both modes. These results concern the raw-feature partition of the journal configuration. They are separate from explanations computed on a standardized or PCA-based partition. The implementation handles legacy list and current multiclass array conventions. In-sample agreement must not be interpreted as held-out fidelity.

This record verifies the clustering labels and the end-to-end modern implementation. It does not assert numerical identity of the original trained LightGBM model or the SHAP arrays.
