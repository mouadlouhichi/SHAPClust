import numpy as np
import pandas as pd
import shap


def class_attributions(model, x):
    """Return (observation, feature, class) raw-margin SHAP values."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    base = np.asarray(explainer.expected_value).reshape(-1)
    expected = (len(x), x.shape[1], len(model.classes_))
    if values.shape != expected or base.shape != (expected[2],):
        raise RuntimeError(f"Unexpected SHAP shape {values.shape}; expected {expected}.")
    raw = np.asarray(model.predict(x, raw_score=True))
    error = float(np.max(np.abs(values.sum(axis=1) + base - raw)))
    if not np.isfinite(error) or error > 1e-8:
        raise RuntimeError(f"SHAP additivity check failed: {error}")
    return values, base, error


def feature_rankings(values, columns):
    importance = np.abs(values).mean(axis=0)
    per_class = pd.DataFrame(importance, index=columns,
                             columns=[f"class_{c}" for c in range(values.shape[-1])])
    per_class["sum_mean_absolute"] = importance.sum(axis=1)
    return per_class.sort_values("sum_mean_absolute", ascending=False)
