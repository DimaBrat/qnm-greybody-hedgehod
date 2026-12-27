"""Computes the results of the paper, prints the tables and draws the four figures.

    python run_all.py                 all CPU cores
    python run_all.py --workers 4     four cores
    python run_all.py --workers 1     no parallel processes
"""
import os

# One linear-algebra thread per process: the parallelism is over tasks. Must precede the numpy import.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")      # figures go to files, no window is opened

import argparse
import json
import time

from hedgehog.parallel import Runner, default_workers


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=default_workers(), help="number of processes (default: all cores)")
    parser.add_argument("--out", default="results", help="output folder (default: results)")
    args = parser.parse_args()

    from hedgehog import compute, figures, greybody, tables

    start = time.perf_counter()
    figure_dir = os.path.join(args.out, "figures")
    os.makedirs(figure_dir, exist_ok=True)
    print("Compiling the integrator (first run only) ...", flush=True)
    greybody.warm_up()
    with Runner(args.workers) as runner:
        print(f"Running on {runner.workers} process(es)", flush=True)
        results = compute.all_results(runner.run)

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    figures.draw(results, figure_dir)
    figures.write_tex(results, figure_dir)

    text = "\n".join(table(results) for table in tables.TABLES)
    with open(os.path.join(args.out, "tables.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)
    print(f"Figures: {figure_dir}. Total time {time.perf_counter() - start:.0f} s.")


if __name__ == "__main__":
    main()
