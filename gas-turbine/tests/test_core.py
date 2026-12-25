import numpy as np
import pandas as pd
import pytest

from shapclust_gt.config import Config, FEATURES_ALL
from shapclust_gt.game import shapley
from shapclust_gt.pipeline import run


def synthetic(tmp_path, n=900, seed=0):
    """Three operating regimes with known structure, written as a headerless yearly file."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, size=(3, len(FEATURES_ALL)))
    labels = rng.integers(0, 3, n)
    x = centres[labels] + rng.normal(0, 1, size=(n, len(FEATURES_ALL))) + 10
    pd.DataFrame(x).to_csv(tmp_path / "gt_2015.csv", header=False, index=False)
    return tmp_path


def test_shapley_efficiency_and_symmetry():
    d = 3
    v = np.array([0, 1, 1, 3, 2, 4, 4, 7], dtype=float)   # v(S) for bit masks 0..7
    phi = shapley(v, d)
    assert abs(phi.sum() - v[-1]) < 1e-12
    assert abs(phi[0] - phi[1]) < 1e-12


@pytest.mark.parametrize("split", ["random", "chronological"])
def test_pipeline_end_to_end(tmp_path, split):
    (tmp_path / "data").mkdir()
    data = synthetic(tmp_path / "data")
    cfg = Config(data_dir=data, output=tmp_path / "out", split=split, plots=False,
                 probe_rows=20, lime_samples=300, bootstrap_resamples=200, random_orders=5,
                 sensitivity_seeds=(43,), fixed_label_seeds=(42, 43))
    r = run(cfg, log=lambda *_: None)
    assert r["exact_game"]["efficiency_error"] < 1e-10
    assert r["treeshap"]["max_additivity_error"] < 1e-6
    assert r["reference"]["fidelity"]["macro_f1"] > 0.9
    assert (tmp_path / "out" / "tables" / "table_3_7_comparison.csv").is_file()
    assert (tmp_path / "out" / "SUMMARY.md").is_file()


def test_year_split_and_fit_all(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for year, seed in ((2014, 1), (2015, 2)):
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, 3, 400)
        centres = np.random.default_rng(0).normal(0, 3, size=(3, len(FEATURES_ALL)))
        x = centres[labels] + rng.normal(0, 1, size=(400, len(FEATURES_ALL))) + 10
        pd.DataFrame(x).to_csv(data / f"gt_{year}.csv", header=False, index=False)
    cfg = Config(data_dir=data, years=(2014, 2015), output=tmp_path / "out", split="year", fit_rows=None,
                 plots=False, probe_rows=10, lime_samples=200, bootstrap_resamples=100, random_orders=3,
                 sensitivity_seeds=(43,), fixed_label_seeds=(42,), game_max_rows=300)
    r = run(cfg, log=lambda *_: None)
    assert (r["n_train"], r["n_test"]) == (400, 400)
    assert r["reference"]["fit_rows"] == 400
    assert r["exact_game"]["rows"] == 300
    assert r["exact_game"]["efficiency_error"] < 1e-10
