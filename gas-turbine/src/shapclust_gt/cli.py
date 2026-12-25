import argparse
from pathlib import Path

from .config import Config, OUTCOMES
from .pipeline import run


def main(argv=None):
    p = argparse.ArgumentParser(description="Explain K-Means clusters of the UCI Gas Turbine data (Chapter 3 protocol).")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--years", type=int, nargs="+", default=[2015])
    p.add_argument("--output", type=Path)
    p.add_argument("--split", choices=("random", "chronological", "year"), default="random")
    p.add_argument("--fit-rows", default="400", help="rows that fit the reference K-Means: a number or 'all'")
    p.add_argument("--all-features", action="store_true", help="cluster on all eleven variables (CO and NOx included)")
    p.add_argument("--download", action="store_true", help="download the UCI zip into --data-dir first")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)
    fit_rows = None if str(a.fit_rows).lower() == "all" else int(a.fit_rows)
    tag = f"gt_{a.years[0]}-{a.years[-1]}" if len(a.years) > 1 else f"gt_{a.years[0]}"
    out = a.output or Path("outputs") / f"{tag}_{a.split}_fit{a.fit_rows}{'_all11' if a.all_features else ''}"
    cfg = Config(data_dir=a.data_dir, years=tuple(a.years), output=out, split=a.split, fit_rows=fit_rows,
                 hold_out=() if a.all_features else OUTCOMES, download=a.download,
                 threads=a.threads, plots=not a.no_plots)
    run(cfg)
