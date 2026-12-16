from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from shapclust.config import Config, FEATURES, ROW_SHA256, JOURNAL_LABEL_SHA256
from shapclust.data import load_wine, surrogate_features, row_fingerprint, sha256_bytes
from shapclust.clustering import fit_partition
from shapclust.pipeline import run

DATA = Path(__file__).resolve().parents[1]/"data"/"winequality-white.csv"


def test_data_and_quality_weight():
    frame = load_wine(DATA)
    assert frame.shape == (4898, 12)
    assert row_fingerprint(frame) == ROW_SHA256
    a, b = surrogate_features(frame, True), surrogate_features(frame, False)
    assert tuple(b.columns) == FEATURES
    assert a.shape == (4898, 12)
    np.testing.assert_allclose(a["quality_weight"], frame.groupby("quality")["quality"].transform("size")/len(frame))


def test_original_partition():
    with threadpool_limits(limits=2):
        partition = fit_partition(load_wine(DATA), Config(data=DATA))
    labels = partition["labels"]
    assert np.bincount(labels).tolist() == [1126, 1796, 1976]
    assert sha256_bytes(labels.astype(np.uint8).tobytes()) == JOURNAL_LABEL_SHA256


def test_both_modes(tmp_path):
    out = tmp_path/"run"
    result = run(Config(data=DATA, output=out, mode="both", plots=False))
    assert result["journal_reference_labels_match"] is True
    assert len(result["surrogates"]["journal"]["features"]) == 12
    assert len(result["surrogates"]["eleven"]["features"]) == 11
    for mode in ("journal", "eleven"):
        assert result["surrogates"][mode]["max_raw_margin_additivity_error"] < 1e-8
        assert (out/mode/"lightgbm.txt").is_file()
        assert (out/mode/"attributions.npz").is_file()
    assert (out/"manifest.json").is_file()
