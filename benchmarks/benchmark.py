# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4"]
# ///
"""Benchmark the C++ LU executables and automatically save PNG graphs."""

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
from contextlib import contextmanager
from importlib.util import find_spec
from itertools import product
from pathlib import Path

if __package__:
    from .plot import generate_plots
else:
    from plot import generate_plots

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build"
METHODS = ("sequential", "threads", "processes", "mpi")


def load_config(path):
    config = json.loads(path.read_text())
    method = path.stem
    if method not in METHODS:
        # Keep supporting custom names for sequential configs.
        if isinstance(config, dict) and "workers" in config:
            raise ValueError(
                "Name the parallel config threads.json, processes.json or mpi.json"
            )
        method = "sequential"
    fields = {"matrix_sizes", "runs_per_size"}
    if method != "sequential":
        fields.add("workers")
    if not isinstance(config, dict) or config.keys() != fields:
        raise ValueError(f"{method} requires exactly {sorted(fields)}")
    workers = config.get("workers", [1])
    if (
        not isinstance(workers, list)
        or not workers
        or any(type(w) is not int or w <= 0 for w in workers)
    ):
        raise ValueError("workers must be a nonempty list of positive integers")
    sizes, runs = config["matrix_sizes"], config["runs_per_size"]
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(type(n) is not int or n <= 0 for n in sizes)
    ):
        raise ValueError("matrix_sizes must be a nonempty list of positive integers")
    if type(runs) is not int or runs <= 0:
        raise ValueError("runs_per_size must be a positive integer")
    return method, sizes, runs, workers


def command(method, size, workers, seed):
    args = [str(BUILD / method), str(size)]
    if method in {"threads", "processes"}:
        args.append(str(workers))
    args.extend(["--frobenius", "--seed", str(seed)])
    if method == "mpi":
        # Open MPI counts physical cores by default. Allow one rank per logical CPU.
        return ["mpirun", "--use-hwthread-cpus", "-n", str(workers), *args]
    return args


def measure(method, size, workers, seed):
    result = subprocess.run(
        command(method, size, workers, seed), capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(
            f"{method} N={size} workers={workers} seed={seed} "
            f"failed ({result.returncode}) {result.stderr.strip()}"
        )
    try:
        timing, residual = result.stdout.splitlines()
        if not residual.startswith("Frobenius residual: "):
            raise ValueError
        seconds = float(timing.removeprefix("Factorisation time: ").removesuffix(" s"))
        norm = float(residual.removeprefix("Frobenius residual: "))
    except ValueError as error:
        raise ValueError(f"unexpected {method} output {result.stdout!r}") from error
    if not math.isfinite(seconds) or not math.isfinite(norm):
        raise ValueError(f"non-finite measurement for size {size}")
    return seconds, norm


@contextmanager
def result_writers(raw_path, summary_path):
    """Keep completed rows on disk even if a later measurement fails."""
    with (
        raw_path.open("w", newline="", buffering=1) as raw,
        summary_path.open("w", newline="", buffering=1) as summary,
    ):
        measurements = csv.writer(raw)
        summaries = csv.writer(summary)
        measurements.writerow(["size", "workers", "run", "time", "residual", "seed"])
        summaries.writerow(["size", "workers", "runs", "mean", "std", "min", "max"])
        yield measurements, summaries


def run_configuration(method, size, workers, seeds, measurements):
    """Record each repetition immediately and return its timing for the summary."""
    times = []
    for run, seed in enumerate(seeds, start=1):
        seconds, norm = measure(method, size, workers, seed)
        measurements.writerow([size, workers, run, seconds, norm, seed])
        times.append(seconds)
    return times


def timing_statistics(times):
    std = statistics.stdev(times) if len(times) > 1 else None
    return statistics.mean(times), std, min(times), max(times)


def print_header(method, runs):
    print(f"{method} LU, {runs} runs per configuration, times in seconds")
    print(
        f"{'Size':>8} {'Workers':>8} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}"
    )


def print_summary(size, workers, mean, std, low, high):
    deviation = f"{std:.6f}" if std is not None else "N/A"
    print(
        f"{size:8} {workers:8} {mean:12.6f} {deviation:>12} {low:12.6f} {high:12.6f}",
        flush=True,
    )


def benchmark(method, sizes, workers, seeds, output):
    raw_path = output / f"{method}_raw.csv"
    summary_path = output / f"{method}_summary.csv"
    with result_writers(raw_path, summary_path) as (measurements, summaries):
        print_header(method, len(seeds))
        for size, count in product(sizes, workers):
            times = run_configuration(method, size, count, seeds, measurements)
            stats = timing_statistics(times)
            summaries.writerow([size, count, len(times), *stats])
            print_summary(size, count, *stats)
    print(f"Saved CSV files in {output}", flush=True)
    generate_plots(raw_path)


def run_benchmarks(paths, output):
    configs = [load_config(path) for path in paths]
    seen = set()
    for method, *_ in configs:
        if method in seen:
            raise ValueError(
                f"Multiple configs for {method} would overwrite the same results"
            )
        seen.add(method)
        executable = BUILD / method
        if not executable.is_file():
            raise FileNotFoundError(f"Build {executable} first with ./rebuild.sh")

    max_runs = max(runs for _, _, runs, _ in configs)
    seeds = random.sample(range(2**32), max_runs)
    output.mkdir(parents=True, exist_ok=True)
    for method, sizes, runs, workers in configs:
        benchmark(method, sizes, workers, seeds[:runs], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "configs",
        type=Path,
        nargs="*",
        metavar="CONFIG",
        help="One JSON config per method",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run all parallelization methods with shared seeds",
    )
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_intermixed_args()
    if args.full and args.configs:
        parser.error("--full cannot be combined with config paths")
    if not args.full and not args.configs:
        parser.error("provide at least one config path or --full")

    paths = args.configs
    if args.full:
        paths = [HERE / "configs" / f"{method}.json" for method in METHODS]
    try:
        run_benchmarks(paths, args.output)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))
