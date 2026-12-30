# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.8,<4"]
# ///
"""Plot LU timings with uv run benchmarks/plot.py [path/to/method_raw.csv]."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "results/sequential_raw.csv"
NAMES = {"threads": "Threaded", "processes": "Multiprocess",
         "mpi": "MPI", "sequential": "Sequential"}
COLORS = ("#174a76", "#bc5100", "#00836e", "#8d4495", "#9d7600")
MARKERS = "os^DX"


def read_times(path):
    samples = defaultdict(list)
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            n, w, t = int(row["size"]), int(row["workers"]), float(row["time"])
            if min(n, w) <= 0 or t <= 0 or not math.isfinite(t):
                raise ValueError(f"Invalid measurement in {path} at N={n}, workers={w}")
            samples[n, w].append(t)
    if not samples:
        raise ValueError(f"No measurements in {path}")
    return {key: (statistics.mean(values),
                  statistics.stdev(values) if len(values) > 1 else None)
            for key, values in sorted(samples.items())}


def scaling(times, baseline):
    speedup, efficiency = {}, {}
    for (n, w), (mean, _) in times.items():
        if (n, 1) not in baseline:
            raise ValueError(f"Missing sequential measurement for N={n}")
        speedup[n, w] = baseline[n, 1][0] / mean
        efficiency[n, w] = 100 * speedup[n, w] / w
    return speedup, efficiency


def timing_curve(ax, xs, points, index=0, label=None):
    color = COLORS[index % len(COLORS)]
    ax.plot(xs, [mean for mean, _ in points], color=color, label=label,
            marker=MARKERS[index % len(MARKERS)], markersize=4, linewidth=1.5)
    for x, (mean, sd) in zip(xs, points):
        if sd is not None:
            ax.errorbar(x, mean, yerr=sd, color=color, capsize=3, linewidth=1)


def runtime_limits(ax, points):
    if all(mean >= (sd or 0) for mean, sd in points):
        ax.set_ylim(bottom=0)


def runtime_plot(plt, times, name, unit):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    workers = sorted({w for _, w in times})
    for i, w in enumerate(workers):
        sizes = [n for n, count in times if count == w]
        timing_curve(ax, sizes, [times[n, w] for n in sizes], i, str(w))
    runtime_limits(ax, times.values())
    ax.set(title=f"{name} LU factorisation  ·  Mean ± 1 sample SD where available",
           xlabel="Matrix dimension N", ylabel="Factorisation time (s)")
    if name != "Sequential":
        ax.legend(title=unit, frameon=False, loc="upper left")
    return fig


def worker_plot(plt, data, name, unit, metric):
    sizes = sorted({n for n, _ in data})
    cols = min(4, len(sizes))
    rows = math.ceil(len(sizes) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols + 1, 2.45 * rows + 1),
                             squeeze=False, layout="constrained")
    runtime = metric == "Scalability"
    subtitle = "Mean ± 1 sample SD where available" if runtime else "Dashed line = ideal scaling"
    fig.suptitle(f"{name} LU  ·  {metric}\n{subtitle}", fontsize=13)
    fig.supxlabel(unit)
    fig.supylabel("Factorisation time (s)" if runtime else metric)
    for ax, n in zip(axes.flat, sizes):
        workers = [w for size, w in data if size == n]
        points = [data[n, w] for w in workers]
        if runtime:
            timing_curve(ax, workers, points)
            runtime_limits(ax, points)
        else:
            ideal = workers if metric == "Speedup" else [100] * len(workers)
            ax.plot(workers, ideal, "--", color="#64748b", linewidth=1)
            ax.plot(workers, points, "o-", color=COLORS[0], markersize=4)
            ax.set_ylim(bottom=0)
        ax.set_title(f"N = {n}", fontsize=10)
        ax.set_xticks(workers)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(sizes):]:
        ax.remove()
    return fig


def generate_plots(raw, baseline=None, target=None):
    """Render a benchmark CSV, using a sibling sequential CSV when available."""
    method = raw.stem.removesuffix("_raw")
    name = NAMES.get(method, "C++")
    unit = "Threads" if method == "threads" else "Processes"
    output = target or raw.with_name(method + "_time.pdf")
    if output.suffix not in {".pdf", ".png", ".svg"}:
        raise ValueError("Choose a PDF, PNG or SVG output")
    times = read_times(raw)
    panels = {}
    if method != "sequential":
        panels["scalability"] = ("Scalability", times)
        source = baseline or raw.with_name("sequential_raw.csv")
        if source.exists() or baseline:
            reference = read_times(source)
            if baseline or all((n, 1) in reference for n, _ in times):
                speed, efficiency = scaling(times, reference)
                panels["speedup"] = ("Speedup", speed)
                panels["efficiency"] = ("Efficiency (%)", efficiency)
        if "speedup" not in panels:
            print(f"No matching baseline in {source}. Skipping speedup and efficiency.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.grid": True, "grid.color": "#e1e7eb",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(fig, path):
        for suffix in ([path.suffix] if target else [".pdf", ".png"]):
            destination = path.with_suffix(suffix)
            fig.savefig(destination, dpi=300)
            print(destination)
        plt.close(fig)

    save(runtime_plot(plt, times, name, unit), output)
    for key, (title, data) in panels.items():
        stem = output.stem if target else method
        save(worker_plot(plt, data, name, unit, title),
             output.with_name(f"{stem}_{key}{output.suffix}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--baseline", type=Path, help="Sequential raw CSV for scaling")
    parser.add_argument("-o", "--output", type=Path, help="Runtime plot path (.pdf, .png or .svg)")
    args = parser.parse_args()
    try:
        generate_plots(args.csv, args.baseline, args.output)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
