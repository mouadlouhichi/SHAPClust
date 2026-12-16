import hashlib

import numpy as np
import pandas as pd

from .config import FEATURES


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_wine(path):
    frame = pd.read_csv(path, sep=";")
    columns = [*FEATURES, "quality"]
    if set(frame.columns) != set(columns):
        raise ValueError("Expected the eleven Wine Quality predictors and quality.")
    frame = frame.loc[:, columns].apply(pd.to_numeric, errors="raise")
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Expected complete, finite numeric observations.")
    return frame


def row_fingerprint(frame):
    values = frame.loc[:, [*FEATURES, "quality"]].to_numpy()
    return sha256_bytes(np.rint(values * 1e6).astype("<i8").tobytes())


def surrogate_features(frame, include_quality_weight):
    x = frame.loc[:, list(FEATURES)].copy()
    if include_quality_weight:
        x["quality_weight"] = frame["quality"].map(
            frame["quality"].value_counts(normalize=True)
        )
    return x
