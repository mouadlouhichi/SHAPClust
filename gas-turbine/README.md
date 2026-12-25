# SHAPClust-GT

Shapley explanations of K-Means clusters on the UCI **Gas Turbine CO and NOx Emission** data, following the Chapter 3 protocol of the thesis (Table E.1): held-out surrogate fidelity, exact silhouette-game Shapley values, TreeSHAP on held-out rows, eight-design sensitivity analysis (72 clustering fits) and a matched TreeSHAP / LIME / random-order perturbation comparison.

It replaces the white Wine Quality study of [SHAPClust](https://github.com/mouadlouhichi/SHAPClust). The perturbation design follows [GameXAI](https://github.com/mouadlouhichi/GameXAI).

## Data

Gas Turbine CO and NOx Emission Data Set, UCI Machine Learning Repository, DOI 10.24432/C5WC95 (CC BY 4.0).
Hourly averages from a gas turbine in north-western Turkey, one file per year (2011–2015, 36,733 rows in all; 7,384 in 2015).
Kaya, H., Tüfekci, P. and Uzun, E. (2019). Predicting CO and NOx emissions from gas turbines: novel data and a benchmark PEMS. *Turkish Journal of Electrical Engineering and Computer Sciences*, 27, 4783–4796.

| Variable | Meaning | Role (default) |
|---|---|---|
| AT, AP, AH | Ambient temperature (°C), pressure (mbar), humidity (%) | clustering |
| AFDP | Air filter difference pressure (mbar) | clustering |
| GTEP | Gas turbine exhaust pressure (mbar) | clustering |
| TIT, TAT | Turbine inlet / after temperature (°C) | clustering |
| TEY | Turbine energy yield (MWh) | clustering |
| CDP | Compressor discharge pressure (mbar) | clustering |
| CO, NOX | Carbon monoxide, nitrogen oxides (mg/m³) | **held out**, like `quality` in the wine study |

`--all-features` clusters on all eleven variables instead.

## Installation

Python 3.11–3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[test]"
```

## Run

```bash
python run.py --download                           # fetch the UCI zip into data/, then run 2015, random 80/20 split
python run.py --years 2011 2012 2013 2014 2015 --split year   # train 2011-2014, test 2015
python run.py --fit-rows all                       # reference K-Means fitted on all training rows
python run.py --split chronological                # worst case: last 20% of the hours (Nov-Dec) held out
python run.py --all-features                       # cluster on all 11 variables
python -m pytest -q
```

If the download fails, get the zip from https://archive.ics.uci.edu/dataset/551 and unzip `gt_2011.csv` … `gt_2015.csv` into `data/`. The manifest records each file's SHA-256 and whether it matches the official file.

Each run writes to a new directory under `outputs/` (it refuses a non-empty one):

| File | Thesis table |
|---|---|
| `tables/table_3_5_fidelity.csv` | 3.5 surrogate fidelity (confusion matrix, per-class P/R/F1) |
| `tables/table_3_2_game_vs_treeshap.csv` | 3.2 exact silhouette game vs mean absolute TreeSHAP |
| `tables/table_3_3_cluster_and_local.csv` | 3.3 per-cluster attribution and one signed local explanation |
| `tables/table_3_6_sensitivity.csv` | 3.6 sensitivity and stability (8 designs) |
| `tables/cluster_selection_heldout.csv` | 3.5.2 held-out silhouette and Davies–Bouldin, k = 2, 3, with/without PCA |
| `tables/table_3_7_comparison.csv` | 3.7 TreeSHAP minus LIME / random, 95% intervals |
| `tables/heldout_outcomes_by_cluster.csv` | CO and NOx by cluster (replaces quality by cluster) |
| `tables/cluster_medians_train.csv` | cluster profiles in original units |
| `figures/` | PCA view, global and per-cluster SHAP, feature profiles, game vs TreeSHAP, outcomes |
| `SUMMARY.md` | all tables in thesis form |
| `manifest.json` | settings, file hashes, efficiency and additivity checks, versions, runtime |

## Protocol (Table E.1, adapted)

| Component | Setting |
|---|---|
| Split | 80/20 rows, seed 42 (`--split year`: train on all years but the last, test on the last; `--split chronological`: last 20% of hours); training-only StandardScaler |
| Reference partition | K-Means k = 3, no PCA, 400 training rows (seed 42; `--fit-rows all` for all training rows), k-means++, 3 restarts, 100 iterations; all rows assigned by the fitted centroids |
| Surrogate | LightGBM multiclass, 80 trees, learning rate 0.05, 31 leaves, depth unlimited, row/column sampling 1.0, seed 42, deterministic column-wise, 2 threads; trained on all training rows in original units |
| Exact Shapley | one player per clustering feature (9 → 512 coalitions; 11 → 2,048); v(S) = silhouette of K-Means refitted on the reference fitting rows restricted to S (a fixed subset of 6,000 if there are more); v(∅) = 0 |
| TreeSHAP | assigned-class raw margin, 600 held-out rows (seed 42); additivity checked |
| Sensitivity | k ∈ {2, 3} × PCA (95% variance) ∈ {no, yes} × fitting rows ∈ {400, all training}; reference seed 42, initialisation seeds 43–46, bootstrap refits 43–46 (scaler, PCA, K-Means and surrogate refitted) = 72 fits; ARI on held-out rows, Spearman ρ of global attribution; fixed-label surrogate bootstraps, seeds 42–46 |
| Matched probes | 120 held-out rows (seed 2026); top three features replaced by / inserted into training medians; 30 random orders per row; LIME regression on the assigned-class raw margin, 2,000 samples, seed 42; 5,000 paired bootstrap resamples; compactness = features for 90% of absolute credit |

The random split matches the wine protocol. Rows are hourly and autocorrelated, so a random-split run also reports the same reference design on a chronological split (`chronological_check`). `--split year` is the recommended time-based check: both sets then cover full seasonal cycles. `run_all.ipynb` runs the three thesis set-ups and zips the results.
