import numpy as np
import shap


def class_shap(model, x):
    """(rows, features, classes) raw-margin TreeSHAP values, base values and additivity error."""
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(x)
    if isinstance(values, list):
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    base = np.asarray(explainer.expected_value).reshape(-1)
    raw = np.asarray(model.predict(x, raw_score=True))
    error = float(np.max(np.abs(values.sum(axis=1) + base - raw)))
    if not np.isfinite(error) or error > 1e-6:
        raise RuntimeError(f"SHAP additivity check failed: {error}")
    return values, base, error


def assigned(values, labels):
    """Attributions of each row's assigned class: (rows, features)."""
    return values[np.arange(len(labels)), :, labels]


def raw_margin(model, x, labels):
    raw = np.asarray(model.predict(x, raw_score=True))
    return raw[np.arange(len(labels)), labels]
