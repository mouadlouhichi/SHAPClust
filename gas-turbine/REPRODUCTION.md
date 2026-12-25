# Reproduction of the Gas Turbine SHAPClust experiment

The original recovered Python source and test files are preserved unchanged. This directory is separate from the historical Wine implementation. The bundled UCI CSVs (CC BY 4.0) are the exact reference inputs; citation and source are in data/README.md and README.md. The reference result archive is unchanged. The original execution notebook is retained privately because it contains a local account path.

## Run from this directory in a new checkout

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-recorded.txt pytest threadpoolctl
unzip data/verified_uci_yearly_csvs.zip -d data
export PYTHONPATH="$PWD/src" MPLBACKEND=Agg
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python -m pip freeze > environment-freeze.txt
python -m pytest -q
for run in A_main_2015_random_fit400 B_time_2011-2014_to_2015_fit400 C_design_2015_random_fitall; do
  python tools/replay_gas.py evidence/thesis_results.zip "$run"
done
python tools/compare_gas_replay.py outputs
```

The wrapper uses exact archived configuration and refuses mismatched data bytes or existing output directories. The frozen comparison checks discrete fields exactly and floating fields at 1e-8 absolute and 1e-7 relative tolerances; runtime and plot file bytes may differ. 

## Verification

All three original experiments have been re-executed on Linux with Python 3.12.16 and the eight recorded direct package versions. The original Python was 3.12.13 on macOS. The four original unit tests passed; all 24 CSV tables and all numerical manifest fields passed. The original full transitive environment lock was unavailable, and the replay venv used system site packages. All 90 fresh artifact fingerprints match the new manifests. The numerical archive contains fresh tables and manifests; original plots remain in thesis_results.zip.

| Run | Correct / evaluated | Macro-F1 | Pipeline seconds |
| --- | ---: | ---: | ---: |
| A | 1461 / 1477 | 0.985556 | 51.88 |
| B | 7132 / 7384 | 0.966975 | 60.05 |
| C | 1448 / 1477 | 0.974260 | 224.80 |

Expect 4–8 min on a comparable CPU, excluding package installation. Runs were concurrently executed with two threads per fit. A and C share the same holdout; B is a chronological year holdout. This is a reproduction of the same experiments on the same dataset, not a new external validation. CO and NOx are held out, so fidelity measures surrogate cluster assignments, not prediction of emissions.

See evidence/replay/receipt.json, comparison.log, environment.json and the archived results. The recovered source and original notebook fingerprints are in evidence/source_recovery.json.
