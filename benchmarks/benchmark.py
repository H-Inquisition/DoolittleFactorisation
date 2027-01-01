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
METHODS = {
    "sequential": "Benchmark sequential factorisation",
    "threads": "Benchmark multithreaded factorisation",
    "processes": "Benchmark local processes using shared memory",
    "mpi": "Benchmark MPI processes with mpirun",
    "cuda": "Benchmark CUDA GPU factorisation",
}


def load_config(path, method):
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    fields = {"matrix_sizes", "runs_per_size"}
    if method != "sequential":
        fields.add("workers")
    if config.keys() != fields:
        raise ValueError(f"{path} requires exactly {sorted(fields)} for {method}")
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
    return sizes, runs, workers


def command(method, size, workers, seed):
    args = [str(BUILD / method), str(size)]
    if method in {"threads", "processes", "cuda"}:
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
    configs = {method: load_config(path, method) for method, path in paths.items()}
    for method in configs:
        executable = BUILD / method
        if not executable.is_file():
            raise FileNotFoundError(f"Build {executable} first with ./rebuild.sh")

    max_runs = max(runs for _, runs, _ in configs.values())
    seeds = random.sample(range(2**32), max_runs)
    output.mkdir(parents=True, exist_ok=True)
    for method, (sizes, runs, workers) in configs.items():
        benchmark(method, sizes, workers, seeds[:runs], output)


def cuda_available():
    executable = BUILD / "cuda"
    if not executable.is_file():
        return False
    try:
        probe = subprocess.run([str(executable), "16", "1"], capture_output=True)
    except OSError:
        return False
    return probe.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for method, description in METHODS.items():
        parser.add_argument(
            f"--{method}",
            type=Path,
            action="append",
            default=[],
            metavar="CONFIG",
            help=description,
        )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run all available methods with baseline.json and parallel.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "results",
        metavar="DIRECTORY",
        help="Save CSVs and PNG graphs here (defaults to benchmarks/results)",
    )
    args = parser.parse_args()

    # Run the baseline before any parallel plots, regardless of flag order.
    paths = {}
    for method in METHODS:
        selected = getattr(args, method)
        if len(selected) > 1:
            parser.error(f"--{method} can only be specified once")
        if selected:
            paths[method] = selected[0]

    if args.full:
        if paths:
            parser.error("--full cannot be combined with individual method flags")
        for method in METHODS:
            if (
                method == "cuda"
                and (BUILD / "sequential").is_file()
                and not cuda_available()
            ):
                print("Skipping cuda (not built or no compatible GPU)", flush=True)
                continue
            filename = "baseline.json" if method == "sequential" else "parallel.json"
            paths[method] = HERE / "configs" / filename
    elif not paths:
        parser.error("choose at least one method or --full")

    try:
        run_benchmarks(paths, args.output)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()