"""Run the Figure 2 Haar-basis Fisher-floor experiment at d=32."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby, product
from math import fsum
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fisher_core import basis, indexed_rng, states
from fps_selection import farthest_start_indices
from large_kernel import LargeFisher
from numerics import Fisher
from search import solve


DIMENSION = 32
SEARCH_OPTIONS = {
    "taus": (0.5, 0.08, 0.008, 0.0008, 0.00008),
    "optimizer": {
        "maxfun": 160,
        "maxiter": 160,
        "ftol": 1e-12,
        "gtol": 1e-8,
        "maxls": 30,
    },
}
DETAIL_FIELDS = ("d", "L", "measurement_id", "starts", "fisher_floor_upper_estimate")
SUMMARY_FIELDS = (
    "d",
    "L",
    "measurements",
    "starts_per_measurement",
    "mean_fisher_floor_upper_estimate",
    "inverse_accuracy",
)


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis-counts", type=positive_integer, nargs="+", required=True)
    parser.add_argument("--measurements", type=positive_integer, default=100,
                        help="number of Haar measurements per basis count (default: 100)")
    parser.add_argument("--candidates", type=positive_integer, default=8000,
                        help="size of the shared Haar-state pool (default: 8000)")
    parser.add_argument("--starts", type=positive_integer, default=800,
                        help="number of farthest-point starts (default: 800)")
    parser.add_argument("--seed", type=int, required=True, help="nonnegative random seed")
    parser.add_argument("--workers", type=positive_integer, default=1,
                        help="number of parallel measurement processes (default: 1)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="path to a new directory for the generated CSVs")
    args = parser.parse_args()
    if min(args.basis_counts) < 2 or len(args.basis_counts) != len(set(args.basis_counts)):
        parser.error("--basis-counts must contain distinct integers of at least 2")
    if args.starts > args.candidates:
        parser.error("--starts cannot exceed --candidates")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output_dir.exists():
        parser.error("--output-dir must designate a new directory")
    return args


def select_starts(seed, candidate_count, start_count):
    # A separate stream chooses the initial FPS index and the processing order.
    rng = indexed_rng(seed, 3001, DIMENSION)
    with threadpool_limits(limits=1):
        candidates = states(seed, DIMENSION, range(candidate_count))
        first = int(rng.integers(candidate_count))
        indices = farthest_start_indices(candidates, start_count, first)
    return np.asfortranarray(candidates[:, rng.permutation(indices)])


def calculate_measurement(task, *, seed, starts):
    basis_count, measurement_id = task
    with threadpool_limits(limits=1):
        # The basis-count parameter does not enter the indexed Haar sampler.
        # The same measurement ID therefore uses a common prefix across counts.
        bases = np.empty((basis_count, DIMENSION, DIMENSION), dtype=np.complex128)
        for index in range(basis_count):
            bases[index] = basis(seed, DIMENSION, measurement_id, index)
        fisher = LargeFisher(bases) if basis_count >= 150 else Fisher(bases)
        best = float("inf")
        for state in starts.T:
            result, _, stages = solve(fisher, state, SEARCH_OPTIONS)
            if not np.isin(stages[:, 4], (0, 1, 2)).all():
                raise RuntimeError(f"Unexpected optimizer status for L={basis_count}, ID={measurement_id}")
            best = min(best, result["best"])
    return DIMENSION, basis_count, measurement_id, starts.shape[1], best


def summarize(details):
    for basis_count, records in groupby(details, key=lambda row: row[1]):
        group = list(records)
        mean = fsum(row[4] for row in group) / len(group)
        if not 0 <= mean < 0.5:
            raise ValueError(f"Invalid mean floor estimate for L={basis_count}: {mean}")
        yield DIMENSION, basis_count, len(group), group[0][3], mean, 1 / (0.5 - mean)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def main():
    args = parse_args()
    starts = select_starts(args.seed, args.candidates, args.starts)
    tasks = product(sorted(args.basis_counts), range(args.measurements))
    calculate = partial(calculate_measurement, seed=args.seed, starts=starts)
    if args.workers == 1:
        details = list(map(calculate, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            details = list(executor.map(calculate, tasks))

    summary = list(summarize(details))
    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "fig2_haar_d32_accuracy_count.csv", SUMMARY_FIELDS, summary)
    write_csv(args.output_dir / "fig2_haar_d32_per_measurement.csv", DETAIL_FIELDS, details)
    print(f"Wrote {len(summary)} basis counts and {len(details)} measurements to {args.output_dir}")


if __name__ == "__main__":
    main()
