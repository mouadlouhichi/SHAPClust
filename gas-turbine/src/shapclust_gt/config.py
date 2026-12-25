from dataclasses import dataclass, field
from pathlib import Path

FEATURES_ALL = ("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP", "CO", "NOX")
OUTCOMES = ("CO", "NOX")
DESCRIPTIONS = {
    "AT": "Ambient temperature (°C)", "AP": "Ambient pressure (mbar)", "AH": "Ambient humidity (%)",
    "AFDP": "Air filter difference pressure (mbar)", "GTEP": "Gas turbine exhaust pressure (mbar)",
    "TIT": "Turbine inlet temperature (°C)", "TAT": "Turbine after temperature (°C)",
    "TEY": "Turbine energy yield (MWh)", "CDP": "Compressor discharge pressure (mbar)",
    "CO": "Carbon monoxide (mg/m³)", "NOX": "Nitrogen oxides (mg/m³)",
}
UCI_ZIP = "https://archive.ics.uci.edu/static/public/551/gas+turbine+co+and+nox+emission+data+set.zip"
# SHA-256 of the official yearly files, as recorded by a third-party copy of the UCI archive.
# A mismatch is reported in the manifest, not treated as an error.
EXPECTED_SHA256 = {
    "gt_2011.csv": "d87ceef9aa59533cc7d924d10de241b1b06ecd11f9b26bab59191ea0f8a76b9a",
    "gt_2012.csv": "be54b9d0e1a7de40c55d32fa489e75de892b000c066b5a09f09a19124ee29100",
    "gt_2013.csv": "13c437bb440ec2045bd12057e6654c41dd4107a661eac16ba2e878e897a08f9e",
    "gt_2014.csv": "c2a03c92c9c3207aad0c6be7de8d9b5b4bfa4720ad0efb2c1f21b6cec4d3f3fa",
    "gt_2015.csv": "9b08f35fde0d4b138232a605db4093c2b8bf9d6757e6f1fbd9534ad616c13591",
}


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    years: tuple = (2015,)
    output: Path = Path("outputs/heldout")
    hold_out: tuple = OUTCOMES          # () clusters on all eleven variables
    split: str = "random"               # "random" (Table E.1), "chronological" (last 20% of hours) or
                                        # "year" (train on all years but the last, test on the last year)
    test_size: float = 0.2
    split_seed: int = 42
    threads: int = 2
    plots: bool = True
    download: bool = False
    # K-Means (Table E.1)
    n_clusters: int = 3
    fit_rows: int = 400                 # rows that fit the reference K-Means; None = all training rows
    design_small_rows: int = 400        # the small fitting size of the sensitivity designs (Table 3.6)
    game_max_rows: int = 6000           # cap on rows of the exact silhouette game (fixed subset, seed 42)
    kmeans_seed: int = 42
    kmeans_n_init: int = 3
    kmeans_max_iter: int = 100
    pca_variance: float = 0.95
    # LightGBM surrogate (Table E.1)
    n_estimators: int = 80
    learning_rate: float = 0.05
    num_leaves: int = 31
    surrogate_seed: int = 42
    # Explanations
    explain_rows: int = 600
    explain_seed: int = 42
    # Sensitivity
    sensitivity_seeds: tuple = (43, 44, 45, 46)
    fixed_label_seeds: tuple = (42, 43, 44, 45, 46)
    # Matched perturbation comparison
    probe_rows: int = 120
    probe_seed: int = 2026
    top_features: int = 3
    random_orders: int = 30
    lime_samples: int = 2000
    lime_seed: int = 42
    bootstrap_resamples: int = 5000
    attribution_mass: float = 0.9

    @property
    def features(self):
        return tuple(f for f in FEATURES_ALL if f not in self.hold_out)
