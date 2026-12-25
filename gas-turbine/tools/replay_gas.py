"""Run original recovered SHAPClust-GT code with the reference manifest settings.

Run from an extracted SHAPClust-GT directory with PYTHONPATH=src.
Do not overwrite existing outputs.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zipfile

from shapclust_gt.config import Config
from shapclust_gt.pipeline import run

RUNS = ('A_main_2015_random_fit400', 'B_time_2011-2014_to_2015_fit400',
        'C_design_2015_random_fitall')

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive', type=Path)
parser.add_argument('run_id', choices=RUNS)
args = parser.parse_args()
with zipfile.ZipFile(args.archive) as archive:
    old = json.loads(archive.read(f'outputs/{args.run_id}/manifest.json'))
cfg = old['config'].copy()
for k in ('data_dir', 'output'):
    cfg[k] = Path(cfg[k])
for k in ('years', 'hold_out', 'sensitivity_seeds', 'fixed_label_seeds'):
    cfg[k] = tuple(cfg[k])
for k, record in old['files'].items():
    assert sha256((cfg['data_dir'] / k).read_bytes()).hexdigest() == record['sha256'], k
assert not cfg['output'].exists(), f"Refusing to overwrite {cfg['output']}"
run(Config(**cfg))
