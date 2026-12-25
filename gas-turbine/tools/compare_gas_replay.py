"""Compare a CLEAN SHAPClust-GT replay with the original recorded outputs.

Usage: python3 tools/compare_gas_replay.py /path/to/clean/SHAPClust-GT/outputs
This checks result values, not the independence of the execution itself.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import zipfile

ARCHIVE = Path(__file__).resolve().parents[1] / 'evidence/thesis_results.zip'
RUNS = ('A_main_2015_random_fit400', 'B_time_2011-2014_to_2015_fit400', 'C_design_2015_random_fitall')
# Frozen before any replay. Exact equality for discrete values; a small tolerance
# for floating point summaries. Rounded table agreement alone is insufficient.
ATOL = 1e-8
RTOL = 1e-7

def compare(a,b,path):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b), f'{path}: keys differ'
        for k in a: compare(a[k],b[k],f'{path}/{k}')
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b), f'{path}: list length differs'
        for i,(x,y) in enumerate(zip(a,b)): compare(x,y,f'{path}/{i}')
    elif isinstance(a,float):
        assert isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=RTOL,abs_tol=ATOL), f'{path}: {a} != {b}'
    else:
        assert type(a)==type(b) and a==b, f'{path}: {a} != {b}'

def parse_cell(s):
    try: return json.loads(s)
    except (ValueError, TypeError): return s

def csv_data(s):
    rows=list(csv.reader(io.StringIO(s)))
    return [rows[0]]+[[parse_cell(c) for c in row] for row in rows[1:]]

def check(out):
    with zipfile.ZipFile(ARCHIVE) as z:
        for run in RUNS:
            prefix=f'outputs/{run}/'
            old=json.loads(z.read(prefix+'manifest.json'))
            new=json.loads((out/run/'manifest.json').read_text())
            for key in old:
                if key in ('runtime_seconds','artifact_hashes'): continue
                if key=='config':
                    # Same settings; only paths may differ in a new checkout.
                    compare({k:v for k,v in old[key].items() if k not in ('data_dir','output')},
                            {k:v for k,v in new[key].items() if k not in ('data_dir','output')},run+'/config')
                else:
                    compare(old[key],new[key],run+'/'+key)
            for f in old['artifact_hashes']:
                # Compare tabular outputs. PDF bytes may vary with render metadata.
                if f.startswith('tables/') and f.endswith('.csv'):
                    compare(csv_data(z.read(prefix+f).decode()),csv_data((out/run/f).read_text()),f'{run}/{f}')
            print(f'{run}: numerical manifest and all CSV tables agree')
    print('All three runs passed the numerical comparison. Retain fresh logs, environment and provenance.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outputs',type=Path)
    args=parser.parse_args()
    check(args.outputs)
