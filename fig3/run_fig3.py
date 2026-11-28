"""Compute the Figure 3 statistics for Haar bases or complete MUBs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby, product
from math import fsum
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from mub_bases import anisotropy_exact, make_mub, prime_power, validate_mub
from state_statistics import summarize_states

# Share the numerical kernels with Figure 2 in the same repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fig2"))
from fisher_core import basis, indexed_rng, states
from fps_selection import farthest_start_indices
from numerics import Fisher
from run_fig2 import SEARCH_OPTIONS, positive_integer, write_csv
from search import solve


METRICS = ("mean_normalized_asymptotic_mse", "mean_fisher_anisotropy")
HAAR_DETAIL_FIELDS = (
    "d", "L", "measurement_id", "sampled_states", "starts", *METRICS,
    "fisher_floor_upper_estimate",
)
HAAR_SUMMARY_FIELDS = (
    "d", "L", "measurements", "sampled_states", "starts_per_measurement", *METRICS,
    "mean_fisher_floor_upper_estimate",
)
MUB_FIELDS = (
    "d", "L", "sampled_states", "starts", *METRICS, "fisher_floor_upper_estimate",
    "exact_mean_fisher_anisotropy", "exact_fisher_floor",
)


def parse_basis_count(value):
    if value == "d+1":
        return value
    count = positive_integer(value)
    if count < 2:
        raise argparse.ArgumentTypeError("expected an integer of at least 2 or d+1")
    return count


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=positive_integer, nargs="+", required=True)
    parser.add_argument("--measurement-type", choices=("haar", "mub", "both"), default="haar")
    parser.add_argument("--basis-counts", type=parse_basis_count, nargs="+",
                        help="Haar basis counts as integers or d+1")
    parser.add_argument("--measurements", type=positive_integer, default=100,
                        help="Haar measurements per dimension and basis count (default: 100)")
    parser.add_argument("--sampled-states", type=positive_integer, default=1000,
                        help="states for the MSE and anisotropy averages (default: 1000)")
    parser.add_argument("--candidates", type=positive_integer, default=8000,
                        help="size of the Haar-state pool for farthest-point sampling (default: 8000)")
    parser.add_argument("--starts", type=positive_integer, default=800,
                        help="number of farthest-point starts per measurement (default: 800)")
    parser.add_argument("--seed", type=int, required=True, help="nonnegative random seed")
    parser.add_argument("--workers", type=positive_integer, default=1,
                        help="number of parallel measurement processes (default: 1)")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="path to a new directory for the generated CSVs")
    args = parser.parse_args()
    if min(args.dimensions) < 2 or len(args.dimensions) != len(set(args.dimensions)):
        parser.error("--dimensions must contain distinct integers of at least 2")
    if args.measurement_type != "mub" and not args.basis_counts:
        parser.error("--basis-counts is required for Haar measurements")
    if args.measurement_type == "mub" and args.basis_counts:
        parser.error("complete MUBs already have d+1 bases")
    if args.measurement_type != "haar":
        for dimension in args.dimensions:
            try:
                prime_power(dimension)
            except ValueError:
                parser.error(f"complete MUBs require a prime-power dimension: {dimension}")
    if args.starts > args.candidates:
        parser.error("--starts cannot exceed --candidates")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.output_dir.exists():
        parser.error("--output-dir must designate a new directory")
    return args


def sample_dimension(dimension, args):
    pool_size = max(args.sampled_states, args.candidates)
    rng = indexed_rng(args.seed, 3001, dimension)
    with threadpool_limits(limits=1):
        pool = states(args.seed, dimension, range(pool_size))
        candidates = pool[:, :args.candidates]
        first = int(rng.integers(args.candidates))
        indices = farthest_start_indices(candidates, args.starts, first)
    sampled = np.asfortranarray(pool[:, :args.sampled_states])
    starts = np.asfortranarray(candidates[:, rng.permutation(indices)])
    return sampled, starts


def floor_estimate(bases, starts):
    fisher = Fisher(bases)
    best = float("inf")
    for state in starts.T:
        result, _, stages = solve(fisher, state, SEARCH_OPTIONS)
        if not np.isin(stages[:, 4], (0, 1, 2)).all():
            raise RuntimeError("Unexpected optimizer status")
        best = min(best, result["best"])
    return best


def evaluate_measurement(task, *, dimension, seed, sampled, starts):
    kind, count, measurement_id = task
    with threadpool_limits(limits=1):
        if kind == "mub":
            bases, _ = make_mub(dimension)
            validate_mub(bases)
        else:
            bases = np.empty((count, dimension, dimension), dtype=np.complex128)
            for index in range(count):
                bases[index] = basis(seed, dimension, measurement_id, index)
        mse, anisotropy = summarize_states(bases, sampled)
        floor = floor_estimate(bases, starts)
    if kind == "mub":
        return kind, (dimension, count, sampled.shape[1], starts.shape[1], mse, anisotropy,
                      floor, anisotropy_exact(dimension), 1 / (dimension + 1))
    return kind, (dimension, count, measurement_id, sampled.shape[1], starts.shape[1],
                  mse, anisotropy, floor)


def initialize_worker(evaluate):
    # Send the shared states once per worker, rather than with every measurement.
    global evaluate_in_worker
    evaluate_in_worker = evaluate


def run_worker(task):
    return evaluate_in_worker(task)


def run_dimension(dimension, args):
    sampled, starts = sample_dimension(dimension, args)
    tasks = []
    if args.measurement_type != "mub":
        counts = sorted({dimension + 1 if value == "d+1" else value for value in args.basis_counts})
        tasks.extend(product(("haar",), counts, range(args.measurements)))
    if args.measurement_type != "haar":
        tasks.append(("mub", dimension + 1, 0))
    evaluate = partial(evaluate_measurement, dimension=dimension, seed=args.seed,
                       sampled=sampled, starts=starts)
    workers = min(args.workers, len(tasks))
    if workers == 1:
        return list(map(evaluate, tasks))
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker,
                             initargs=(evaluate,)) as executor:
        return list(executor.map(run_worker, tasks))


def summarize_haar(details):
    for (d, count), records in groupby(details, key=lambda row: row[:2]):
        group = list(records)
        measurements = len(group)
        mse = "" if (d, count) == (2, 3) else fsum(row[5] for row in group) / measurements
        anisotropy = fsum(row[6] for row in group) / measurements
        floor = fsum(row[7] for row in group) / measurements
        yield d, count, measurements, group[0][3], group[0][4], mse, anisotropy, floor


def main():
    args = parse_args()
    haar, mub = [], []
    for dimension in sorted(args.dimensions):
        for kind, row in run_dimension(dimension, args):
            (haar if kind == "haar" else mub).append(row)
    args.output_dir.mkdir(parents=True)
    if haar:
        write_csv(args.output_dir / "fig3_haar_per_measurement.csv", HAAR_DETAIL_FIELDS, haar)
        write_csv(args.output_dir / "fig3_haar_by_dimension.csv", HAAR_SUMMARY_FIELDS, summarize_haar(haar))
    if mub:
        write_csv(args.output_dir / "fig3_mub_by_dimension.csv", MUB_FIELDS, mub)
    print(f"Wrote {len(haar)} Haar measurements and {len(mub)} complete MUBs to {args.output_dir}")


if __name__ == "__main__":
    main()
