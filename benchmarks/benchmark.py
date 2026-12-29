"""Benchmark the C++ LU executables using their internal timers."""

import argparse
import csv
import json
from itertools import product
import math
from pathlib import Path
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "cpp/build"


def load_config(path):
    config = json.loads(path.read_text())
    method = path.stem
    if method not in {"sequential", "threads", "processes", "mpi"}:
        # Keep supporting custom names for sequential configs.
        if isinstance(config, dict) and "workers" in config:
            raise ValueError("Name the parallel config threads.json, processes.json or mpi.json")
        method = "sequential"
    fields = {"matrix_sizes", "runs_per_size"}
    if method != "sequential":
        fields.add("workers")
    if not isinstance(config, dict) or config.keys() != fields:
        raise ValueError(f"{method} requires exactly {sorted(fields)}")
    workers = config.get("workers", [1])
    if not isinstance(workers, list) or not workers or any(
        type(w) is not int or w <= 0 for w in workers
    ):
        raise ValueError("workers must be a nonempty list of positive integers")
    sizes, runs = config["matrix_sizes"], config["runs_per_size"]
    if not isinstance(sizes, list) or not sizes or any(
        type(n) is not int or n <= 0 for n in sizes
    ):
        raise ValueError("matrix_sizes must be a nonempty list of positive integers")
    if type(runs) is not int or runs <= 0:
        raise ValueError("runs_per_size must be a positive integer")
    return method, sizes, runs, workers


def command(method, size, workers):
    args = [str(BUILD / method), str(size)]
    if method == "mpi":
        # Open MPI counts physical cores by default. Allow one rank per logical CPU.
        return ["mpirun", "--use-hwthread-cpus", "-n", str(workers), *args]
    if method != "sequential":
        args.append(str(workers))
    return args


def measure(method, size, workers):
    result = subprocess.run(command(method, size, workers), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{method} N={size} workers={workers} failed ({result.returncode}) {result.stderr.strip()}")
    try:
        timing, *extra = result.stdout.splitlines()
        seconds = float(timing.removeprefix("Factorisation time: ").removesuffix(" s"))
        norm = None
        if extra:
            residual, = extra
            if not residual.startswith("Frobenius residual: "):
                raise ValueError
            norm = float(residual.removeprefix("Frobenius residual: "))
    except ValueError as error:
        raise ValueError(f"unexpected {method} output {result.stdout!r}") from error
    if not math.isfinite(seconds) or (norm is not None and not math.isfinite(norm)):
        raise ValueError(f"non-finite measurement for size {size}")
    return seconds, norm


def benchmark(method, sizes, runs, workers, output):
    executable = BUILD / method
    if not executable.is_file():
        raise FileNotFoundError(f"Build {executable} first with sh cpp/rebuild.sh")
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{method}_raw.csv").open("w", newline="") as raw, \
            (output / f"{method}_summary.csv").open("w", newline="") as summary:
        measurements = csv.writer(raw)
        summaries = csv.writer(summary)
        measurements.writerow(["size", "workers", "run", "time", "residual"])
        summaries.writerow(["size", "workers", "runs", "mean", "std", "min", "max"])
        print(f"{method} LU, {runs} runs per configuration, times in seconds")
        print(f"{'Size':>8} {'Workers':>8} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
        for size, count in product(sizes, workers):
            times = []
            for run in range(1, runs + 1):
                seconds, norm = measure(method, size, count)
                measurements.writerow([size, count, run, seconds, norm])
                raw.flush()
                times.append(seconds)
            mean = statistics.mean(times)
            std = statistics.stdev(times) if runs > 1 else None
            low, high = min(times), max(times)
            summaries.writerow([size, count, runs, mean, std, low, high])
            summary.flush()
            deviation = f"{std:.6f}" if std is not None else "N/A"
            print(f"{size:8} {count:8} {mean:12.6f} {deviation:>12} {low:12.6f} {high:12.6f}", flush=True)
    print(f"Saved CSV files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?", default=HERE / "configs/sequential.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    try:
        benchmark(*load_config(args.config), args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
