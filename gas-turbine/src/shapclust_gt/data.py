import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURES_ALL, UCI_ZIP, EXPECTED_SHA256


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def download(data_dir, url=UCI_ZIP):
    """Download the UCI zip and extract the yearly CSV files into data_dir."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url, timeout=120).read()))
    written = []
    for name in archive.namelist():
        base = Path(name).name
        if base.startswith("gt_") and base.endswith(".csv"):
            (data_dir / base).write_bytes(archive.read(name))
            written.append(base)
    return sorted(written)


def _read_year(path):
    frame = pd.read_csv(path)
    if not set(FEATURES_ALL).issubset(frame.columns):
        frame = pd.read_csv(path, header=None, names=list(FEATURES_ALL))
    frame = frame.loc[:, list(FEATURES_ALL)].apply(pd.to_numeric, errors="raise")
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"Expected complete, finite numeric observations in {path}.")
    return frame


def load_gas_turbine(data_dir, years):
    """Concatenate the requested yearly files in time order; return the frame and file records."""
    frames, records = [], {}
    for year in years:
        path = Path(data_dir) / f"gt_{year}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: run with --download or put the UCI files in {data_dir}.")
        digest = sha256_bytes(path.read_bytes())
        records[path.name] = {"sha256": digest, "matches_expected": EXPECTED_SHA256.get(path.name) == digest}
        part = _read_year(path)
        records[path.name]["rows"] = len(part)
        part.insert(0, "year", year)
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True)
    frame.insert(1, "hour_index", np.arange(len(frame)))
    return frame, records


def split_rows(n, cfg, years=None):
    if cfg.split == "random":
        rng = np.random.default_rng(cfg.split_seed)
        order = rng.permutation(n)
        n_test = int(round(cfg.test_size * n))
        return np.sort(order[n_test:]), np.sort(order[:n_test])
    if cfg.split == "chronological":
        cut = int(round((1 - cfg.test_size) * n))
        return np.arange(cut), np.arange(cut, n)
    if cfg.split == "year":
        years = np.asarray(years)
        last = years.max()
        if (years == last).all():
            raise ValueError("split 'year' needs at least two years (e.g. --years 2011 2012 2013 2014 2015)")
        return np.flatnonzero(years != last), np.flatnonzero(years == last)
    raise ValueError("split must be 'random', 'chronological' or 'year'")
