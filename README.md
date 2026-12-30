# Doolittle factorisation

C++20 generates random matrices and performs LU factorisation without pivoting.
Python runs benchmarks, summarises measurements and plots the results.

## Layout

```text
CMakeLists.txt       C++ targets and dependencies
rebuild.sh           Release build in build/
apps/                One <method>_main.cpp entry point per executable
include/             C++ headers
src/                 LU algorithms, matrix operations and CLI helpers
benchmarks/
    benchmark.py     Command-line runner for measurements, CSVs and PNGs
    plot.py          Plotting module used by benchmark.py
    configs/         Matrix sizes, worker counts and repetitions
    results/         Local CSVs and PNG graphs, ignored by Git
```

## Build

Run from the repository root on a Unix-like system with CMake 3.20+, a C++20
compiler, Open MPI development files and `mpirun`.

```sh
./rebuild.sh
```

## Run the executables

```sh
./build/sequential 256
./build/threads 256 2
./build/processes 256 2
mpirun -n 2 ./build/mpi 256
```

By default, each executable selects a random seed in C++ and reports only
the factorisation time. Matrix entries are drawn uniformly from [−100, 100).
MPI rank zero generates the matrix and broadcasts it to all ranks.

All four executables accept two independent options after the positional arguments.

- `--seed SEED` uses an unsigned decimal integer, including zero. The same
  size and seed reproduce the same matrix across methods on a given build.
- `--frobenius` computes and prints the Frobenius residual after timing.

To reproduce a matrix and verify its factorisation, run
`./build/threads 256 2 --seed 13 --frobenius`.

## Benchmark and plot

Run `benchmarks/benchmark.py` with Python 3.10+ and Matplotlib. The examples
use `uv run` to manage dependencies. To use an existing Python environment,
install Matplotlib with `python3 -m pip install 'matplotlib>=3.8,<4'` and
replace `uv run` with `python3` in the commands below.

Choose either `--full` or one or more JSON configs. There is no default method.
Use a fresh output directory for each experiment. Rerunning a method in
the same directory replaces its CSVs and plots.

To compare all methods, use `--full`. The runner reads the
four files in `benchmarks/configs/` and runs sequential, threads, processes
and MPI in that order. The sequential results supply the speedup baseline.

```sh
uv run benchmarks/benchmark.py --full --output benchmarks/results/experiment-01
```

To compare selected methods, list their configs in execution order. Put
sequential first for automatic speedup and efficiency plots. Each method
can appear once because its output filenames are fixed.

```sh
uv run benchmarks/benchmark.py \
    benchmarks/configs/sequential.json benchmarks/configs/threads.json \
    --output benchmarks/results/experiment-02
```

To measure just one method, pass its config.

```sh
uv run benchmarks/benchmark.py benchmarks/configs/threads.json --output benchmarks/results/threads-only
```

Each invocation draws a fresh list of distinct random seeds, one per
repetition. The same repetition uses the same seed across all sizes,
methods and worker counts in that invocation. Separate invocations draw
independent lists. The runner passes `--frobenius` and `--seed` to C++.
To replay a run, pass its raw CSV `seed` value to the executable with `--seed`.

The C++ timer excludes matrix generation and the Frobenius residual check.
Raw CSVs record the size, worker count, run number, time in seconds, residual
and seed. Summaries contain the mean, sample standard deviation, minimum and
maximum. Timing variation includes both input differences and execution noise.

The runner automatically saves PNG graphs in the output directory after
each method finishes. You can share the PNGs alone. The CSVs stay available
locally for analysis.

All axes are linear. Timing error bars show one sample standard deviation
when at least two measurements are available.
Speedup divides the sequential mean by the parallel mean for the same size.
Efficiency divides speedup by the worker count and expresses it as a percentage.
