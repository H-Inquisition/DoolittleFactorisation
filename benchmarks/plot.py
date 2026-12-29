"""Plot LU timings from the raw benchmark CSV as a vector figure."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "results/sequential_raw.csv"


def read_times(path):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            size, seconds = int(row["size"]), float(row["time"])
            workers = int(row["workers"])
            if workers <= 0 or size <= 0 or seconds <= 0 or not math.isfinite(seconds):
                raise ValueError("Expected positive workers, sizes and finite positive times")
            groups[workers][size].append(seconds)
    if not groups:
        raise ValueError("No measurements found")
    return {w: dict(sorted(times.items())) for w, times in sorted(groups.items())}


def canvas(width):
    grid = "#dce4e9"
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="750" '
           f'viewBox="0 0 {width} 750">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#192f42">']

    def label(x, y, text, size=15, anchor="middle", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}">{text}</text>')

    def line(x1, y1, x2, y2, color=grid, stroke=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{stroke}"/>')

    def dot(x, y, radius, color):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')

    return svg, label, line, dot


def overview(series, name):
    sizes = sorted({n for groups in series.values() for n in groups})
    width = max(1050, 68 * len(sizes) + 130, 155 * len(series) + 120)
    svg, label, line, dot = canvas(width)
    colors = ["#25476e", "#c94c18", "#007f72", "#924692", "#996800"]
    unit = "Threads" if name == "Threaded" else "Workers"
    label(44, 46, f"{name} LU factorisation", 26, "start", 700)
    label(44, 78, "Mean runtime in seconds   ·   Error bars show ±1 sample standard deviation", 16, "start")
    label(44, 121, unit, 16, "start", 700)
    points = {}
    for workers, groups in series.items():
        points[workers] = [(n, statistics.mean(t), statistics.stdev(t) if len(t) > 1 else 0)
                           for n, t in groups.items()]
    high = max(mean + sd for row in points.values() for _, mean, sd in row)
    low = min(0, min(mean - sd for row in points.values() for _, mean, sd in row))
    scale = 10 ** math.floor(math.log10((high - low) / 8))
    step = math.ceil((high - low) / (8 * scale)) * scale
    first, last = math.floor(low / step), math.ceil(high / step)

    def y(value):
        return 655 - 490 * (value / step - first) / (last - first)

    def x(n):
        if len(sizes) == 1:
            return width / 2
        return 104 + (width - 164) * (n - sizes[0]) / (sizes[-1] - sizes[0])

    for tick in range(first, last + 1):
        pos = y(tick * step)
        line(90, pos, width - 45, pos, "#dce4e9" if tick else "#8296a3")
        label(76, pos + 5, f"{tick * step:g}", 14, "end")
    for n in sizes:
        label(x(n), 684, n, 14)
    label(width / 2, 725, "Matrix dimension N (N × N)", 16)
    for i, (workers, row) in enumerate(points.items()):
        color = colors[i % len(colors)]
        dash = ["none", "10 4", "none", "5 4", "2 4"][i % 5]
        key = 158 + 145 * i
        coords = " ".join(f"{x(n)},{y(mean)}" for n, mean, _ in row)
        for path in (coords, f"{key},116 {key+55},116"):
            svg.append(f'<polyline points="{path}" stroke="{color}" stroke-width="2.5" '
                       f'stroke-dasharray="{dash}" fill="none"/>')
        dot(key + 27, 116, 4, color)
        label(key + 66, 121, workers, 16, "start")
        for n, mean, sd in row:
            pos = x(n)
            svg.append(f'<g><title>{workers} {unit.lower()}, N={n}, mean={mean:.6g} s</title>')
            if sd:
                top, bottom = y(mean + sd), y(mean - sd)
                line(pos, top, pos, bottom, color, 1.5)
                for cap in (top, bottom):
                    line(pos - 5, cap, pos + 5, cap, color, 1.5)
            dot(pos, y(mean), 4, color)
            svg.append("</g>")
    return "\n".join(svg + ["</g></svg>"])


def plot(groups, title):
    left, right = 115, max(845, 120 * len(groups))
    width = right + 85
    blue, orange, grid = "#146682", "#bb501c", "#dce4e9"
    svg, label, line, dot = canvas(width)
    means = [statistics.mean(times) for times in groups.values()]
    offsets = [[100 * (t - mean) / mean for t in times]
               for times, mean in zip(groups.values(), means)]
    # Round up to a readable tick interval with room for point labels.
    interval = max(means) * 1.1 / 5
    unit = 10 ** math.floor(math.log10(interval))
    time_step = math.ceil(interval / unit) * unit
    peak = max(abs(v) for values in offsets for v in values)
    for values in offsets:
        if len(values) > 1:
            peak = max(peak, statistics.stdev(values))
    half = max(0.01, peak * 0.55)
    scale = 10 ** math.floor(math.log10(half))
    step = math.ceil(half / scale) * scale
    center = (left + right) / 2
    label(32, 42, title, 26, "start", 700)
    label(32, 84, "A    Mean runtime (seconds)", 17, "start", 700)
    label(32, 417, "B    Deviation from the mean (%)", 17, "start", 700)
    dot(right - 280, 411, 4, blue)
    label(right - 268, 416, "Individual run", 14, "start")
    line(right - 145, 403, right - 145, 419, orange, 4)
    label(right - 133, 416, "±1 sample SD", 14, "start")

    def runtime_y(seconds):
        return 355 - 240 * seconds / (5 * time_step)

    def deviation_y(percent):
        return 550 - 50 * percent / step

    for tick in range(6):
        y = runtime_y(tick * time_step)
        line(left, y, right, y)
        label(left - 12, y + 5, f"{tick * time_step:g}", anchor="end")
    for tick in range(-2, 3):
        y = deviation_y(tick * step)
        line(left, y, right, y, grid if tick else "#8296a3")
        label(left - 12, y + 5, f"{tick * step:g}", anchor="end")

    # Treat tested sizes as categories so arbitrary lists remain legible.
    spacing = (right - left) / len(groups)
    for i, (size, mean, values) in enumerate(zip(groups, means, offsets)):
        x = left + (i + 0.5) * spacing
        y = runtime_y(mean)
        line(x, 115, x, 355)
        dot(x, y, 5, blue)
        label(x, y - 12, f"{mean:.4g}", 14, weight=700)
        if len(values) > 1:
            sd = statistics.stdev(values)
            top, bottom = deviation_y(sd), deviation_y(-sd)
            line(x, top, x, bottom, orange, 3)
            for cap in (top, bottom):
                line(x - 10, cap, x + 10, cap, orange, 3)
        for j, value in enumerate(values):
            jitter = (j - (len(values) - 1) / 2) * min(10, 64 / len(values))
            dot(x + jitter, deviation_y(value), 3.7, blue)
        for baseline in (379, 674):
            label(x, baseline, size, 15, weight=700)
        label(x, 695, f"n = {len(values)}", 13)
    label(center, 730, "Matrix dimension N (N × N)", 16)
    return "\n".join(svg + ["</g></svg>"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.csv.with_suffix(".svg")
    try:
        if output.suffix.lower() != ".svg":
            parser.error("Output must be an SVG file")
        method = args.csv.stem.removesuffix("_raw")
        name = {"mpi": "MPI", "threads": "Threaded", "processes": "Multiprocess",
                "sequential": "Sequential"}.get(method, "C++")
        series = read_times(args.csv)
        if len(series) > 1:
            output.write_text(overview(series, name), encoding="utf-8")
            print(output)
        for workers, groups in series.items():
            target = output
            title = f"{name} LU factorisation"
            if method != "sequential" or len(series) > 1 or workers != 1:
                title += f" · {workers} worker" + ("s" if workers != 1 else "")
            if len(series) > 1:
                target = output.with_name(f"{output.stem}_{workers}w.svg")
            target.write_text(plot(groups, title), encoding="utf-8")
            print(target)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
