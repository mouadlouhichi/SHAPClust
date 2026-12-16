# SHAPClust

Explainable clustering of the UCI white Wine Quality dataset with K-Means, LightGBM and TreeSHAP. The implementation provides reusable modules and a command-line workflow.

## Installation

Python 3.11–3.13; the verification run used Python 3.13.5.

```bash
git clone https://github.com/luigi-saas/SHAPClust.git
cd SHAPClust
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

On macOS, LightGBM may require `brew install libomp`. On Windows, activate the virtual environment with `.venv\Scripts\activate`.

## Run

```bash
python run.py
python run.py --mode eleven --output outputs/eleven
python run.py --mode both --output outputs/comparison
python run.py --mode both --sweep --output outputs/full
python -m pytest -q
```

The default uses the bundled official white-wine CSV and writes results to `outputs/journal/`. Use `--data PATH` for another CSV with the same schema. Use `--threads 12` to set the CPU budget. The optional `--sweep` runs the original standardized K-Means and Gaussian-mixture comparisons for k=2 through 10; it is omitted by default because it is more computationally expensive.

## Experimental procedure

1. Load 4,898 white wines with eleven physicochemical predictors.
2. Standardize the predictors for descriptive analysis and two-dimensional PCA visualization.
3. Fit the final three-cluster K-Means on **raw** physicochemical predictors, seed 1023. One initialization is explicit because it reproduces all 4,898 cluster assignments in the reference partition.
4. Fit a multiclass LightGBM classifier to the induced assignments: seed 1301, 100 estimators, learning rate 0.1, 31 leaves, class-imbalance option enabled.
5. Calculate TreeSHAP values for all class outputs and export global and cluster-specific explanations.

The `journal` mode includes the quality weight (empirical frequency of the observed quality category) in the surrogate, as in the journal configuration. The `eleven` mode excludes it; `both` compares the two surrogates on identical cluster assignments. The quality target and quality weight are excluded from K-Means in both modes. PCA is used for visualization, not the final clustering fit. The default modes are full-data descriptive experiments; their assignment agreement is **in-sample**, not a held-out validation result.

## Project structure

```text
SHAPClust/
├── data/
│   └── winequality-white.csv
├── src/shapclust/
│   ├── config.py
│   ├── data.py
│   ├── clustering.py
│   ├── surrogate.py
│   ├── explain.py
│   ├── plots.py
│   ├── pipeline.py
│   └── cli.py
├── tests/
├── docs/
├── pyproject.toml
├── requirements.txt
└── run.py
```

Results include cluster assignments, PCA coordinates, feature rankings, class-output SHAP arrays and baselines, predicted probabilities, LightGBM model, diagnostic metrics, and figures (PNG/PDF). The manifest records versions, seeds, configurations, hashes, and numerical additivity. Generated outputs are ignored by Git. Each run requires an empty output directory to protect earlier results. See [verified execution](docs/verification.md) for the initial end-to-end run.

## Sources and attribution

See [experiment protocol](docs/experiment.md) for the journal and eleven-feature configurations.

Dataset: P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis, *Wine Quality*, UCI Machine Learning Repository (2009), [DOI: 10.24432/C56S3T](https://doi.org/10.24432/C56S3T), CC BY 4.0. The dataset license does not determine the license of the software.
