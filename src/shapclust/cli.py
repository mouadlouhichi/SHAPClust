import argparse
import json
from pathlib import Path

from .config import Config
from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Explain Wine Quality cluster assignments.")
    parser.add_argument("--data", type=Path, default=Config.data)
    parser.add_argument("--mode", choices=("journal", "eleven", "both"), default="journal")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    cfg = Config(data=args.data, output=args.output or Path("outputs")/args.mode,
                 mode=args.mode, threads=args.threads, sweep=args.sweep, plots=not args.no_plots)
    report = run(cfg)
    print(json.dumps({"cluster_counts": report["cluster_counts"],
                      "journal_reference_labels_match": report["journal_reference_labels_match"],
                      "surrogates": report["surrogates"]}, indent=2))
    print(f"Results: {cfg.output.resolve()}")
