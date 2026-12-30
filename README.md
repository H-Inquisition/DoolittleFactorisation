# Doolittle factorisation

Factor a random square matrix into **A = LU** without pivoting. Choose a
sequential C++20 implementation, threads, local processes or MPI. The
Python benchmark runner compares the implementations and saves CSVs and
PNG graphs automatically.

Run all commands from the **repository root** in a Unix-like shell.

## Build and run

Install CMake 3.20+, a C++20 compiler and standard library, and Open MPI
with its development files and `mpirun`. The build requires Open MPI even
if you only plan to run the sequential executable. Python is optional for
direct C++ runs.

Build all four executables in Release mode and time a 256 × 256 matrix.

```sh
./rebuild.sh
./build/sequential 256
```

By default, C++ picks a random seed and prints only the factorisation time
in seconds. To compare all four methods on the **same matrix** and check
the result, use the same size and seed in each command.

```sh
./build/sequential 256 --seed 13 --frobenius
./build/threads 256 2 --seed 13 --frobenius
./build/processes 256 2 --seed 13 --frobenius
mpirun -n 2 ./build/mpi 256 --seed 13 --frobenius
```

| Argument | Meaning |
| --- | --- |
| `256` | Matrix dimension N. C++ draws N × N entries uniformly from [−100, 100). |
| `2` after the dimension | Total threads or local processes, including the calling thread or parent process. |
| `mpirun -n 2` | Start two MPI ranks. Rank zero generates the matrix and broadcasts it. |
| `--seed 13` | Reproduce the input on the same build. Any unsigned decimal seed, including zero, is valid. |
| `--frobenius` | Compute and print the Frobenius norm of LU − A after timing. |

Both flags are optional and can appear in either order after the positional
arguments. Matrix generation and verification are excluded from the timer.

## Run benchmarks

Build the C++ executables first. The runner needs Python 3.10+ and Matplotlib.
Choose one setup below.

**With uv**, run the following command to load the dependencies declared in
the script and see all available flags.

```sh
uv run benchmarks/benchmark.py --help
```

**With Python and pip**, create a virtual environment and activate it in
your current shell. On Debian or Ubuntu, install `python3-venv` if the
`venv` command reports that `ensurepip` is missing.

```sh
python3 -m venv build/venv
. build/venv/bin/activate
python3 -m pip install 'matplotlib>=3.8,<4'
python3 benchmarks/benchmark.py --help
```

With the virtual environment active, replace `uv run` with `python3` in
the examples below.

### Try a small comparison

Copy this entire block to run sequential and threaded LU at two matrix
sizes with three repetitions each. It creates a fresh directory, writes both
configs there and lists the resulting graphs. The bundled configs stay unchanged.

```sh
mkdir -p benchmarks/results
out=$(mktemp -d benchmarks/results/quick.XXXXXX)
cat > "$out/baseline.json" <<'JSON'
{
    "matrix_sizes": [256, 512],
    "runs_per_size": 3
}
JSON
cat > "$out/parallel.json" <<'JSON'
{
    "matrix_sizes": [256, 512],
    "workers": [1, 2],
    "runs_per_size": 3
}
JSON
uv run benchmarks/benchmark.py \
    --sequential "$out/baseline.json" \
    --threads "$out/parallel.json" \
    --output "$out"
ls "$out"/*.png
```

Expect 18 measurements and five PNGs. Open `threads_speedup.png` to see
how the threaded runs compare with the sequential baseline.

### Use the bundled configs

Choose `--full` or one or more method flags, each followed by a JSON path.
**Use a fresh output directory for each experiment.** Reusing a directory
overwrites matching files and can mix new timings with an old baseline.
If you omit `--output`, results go to `benchmarks/results/`.

**One method** — measure threads at every configured worker count.

```sh
uv run benchmarks/benchmark.py \
    --threads benchmarks/configs/parallel.json \
    --output benchmarks/results/threads-only
```

**Selected methods** — compare threads and local processes against the same
sequential baseline. Both parallel methods use the same config.

```sh
uv run benchmarks/benchmark.py \
    --sequential benchmarks/configs/baseline.json \
    --threads benchmarks/configs/parallel.json \
    --processes benchmarks/configs/parallel.json \
    --output benchmarks/results/local-comparison
```

**MPI with a baseline** — the runner launches `mpirun` for each rank count.

```sh
uv run benchmarks/benchmark.py \
    --sequential benchmarks/configs/baseline.json \
    --mpi benchmarks/configs/parallel.json \
    --output benchmarks/results/mpi-comparison
```

**Full benchmark** — run sequential, threads, processes and MPI in that order.

```sh
uv run benchmarks/benchmark.py --full --output benchmarks/results/full
```

The bundled configs cover 16 dimensions from 100 to 1600 in steps of 100,
five repetitions and 1, 2, 4, 8 and 16 workers per parallel method. A full
run collects **1,280 measurements**. If Open MPI reports too few slots,
use a custom parallel config with fewer workers and pass it to `--mpi`.

### Configure a comparison

- `--sequential` takes a config with `matrix_sizes` and `runs_per_size`.
- `--threads`, `--processes` and `--mpi` also require a `workers` list.
- Sizes, worker counts and repetition counts are positive integers. Config
  filenames are arbitrary. The flag selects the method.
- Each method can appear once. The runner always executes selected methods
  in the same order as `--full`, so sequential results are available first.

Each invocation draws a fresh random seed per repetition and passes it to
C++ with `--seed`. All selected methods and worker counts use the same seed
for a given repetition. Include `--sequential` and the parallel methods in
**one command** with matching sizes and repetition counts for a fair comparison.

## Read the results

The runner prints a timing summary and generates PNG graphs after each
method finishes. Share the PNGs directly. The CSVs let you inspect individual
runs or reproduce a matrix using its size and seed.

| Example output | Contents |
| --- | --- |
| `threads_raw.csv` | Size, workers, run number, seconds, Frobenius residual and seed for each measurement. |
| `threads_summary.csv` | Run count, mean, sample standard deviation, minimum and maximum time per size and worker count. |
| `threads_time.png` | Mean time against matrix dimension, with one curve per worker count. |
| `threads_scalability.png` | Mean time against worker count for each size. |
| `threads_speedup.png` | Sequential mean divided by parallel mean at the same size. |
| `threads_efficiency.png` | Speedup divided by worker count, expressed as a percentage. |

Sequential runs produce the two CSVs and a time graph. Parallel runs also
produce a scalability graph. Speedup and efficiency graphs require a
`sequential_raw.csv` covering all measured sizes in the same directory.

All axes are linear. Timing error bars show one sample standard deviation
when at least two measurements are available. Variation includes both
input differences and execution noise. Every benchmark run enables
`--frobenius` outside the timed interval.

## Project layout

```text
CMakeLists.txt       C++ targets and dependencies
rebuild.sh           Release build in build/
apps/                One <method>_main.cpp entry point per executable
include/             C++ headers
src/                 LU algorithms, matrix operations and CLI helpers
benchmarks/
    benchmark.py     Command-line runner for measurements, CSVs and PNGs
    plot.py          Plotting module used by benchmark.py
    configs/         Baseline and parallel JSON configs
    results/         Local CSVs and PNG graphs, ignored by Git
```
