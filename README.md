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
    benchmark.py     Runner and CSV summaries
    plot.py          Timing, scalability, speedup and efficiency plots
    configs/         Matrix sizes, worker counts and repetitions
    results/         Local CSVs and plots, ignored by Git
```

## Build

Run from the repository root on a Unix-like system with CMake 3.20+, a C++20
compiler, Open MPI development files and `mpirun`. Use Python 3.10+ and `uv`
for the benchmark scripts.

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

Use a fresh output directory for each experiment. Rerunning a method in
the same directory replaces its CSVs and plots. Run sequential first so
parallel plots can use the matching baseline.

```sh
out=benchmarks/results/experiment-01
for method in sequential threads processes mpi; do
    uv run benchmarks/benchmark.py "benchmarks/configs/$method.json" --output "$out"
done
```

The benchmark runner explicitly passes both `--frobenius` and `--seed`.
For each size and worker count, it starts at seed 12 and increments
it once per repetition. With five runs, every method uses seeds 12 through
16 in order. To replay a run, pass its raw CSV `seed` value to `--seed`.

The C++ timer excludes matrix generation and the Frobenius residual check.
Raw CSVs record the size, worker count, run number, time in seconds, residual
and seed. Summaries contain the mean, sample standard deviation, minimum and
maximum. Timing variation includes both input differences and execution noise.

The runner saves PDF and PNG plots with linear axes. Timing error bars show
one sample standard deviation when at least two measurements are available.
Speedup divides the sequential mean by the parallel mean for the same size.
Efficiency divides speedup by the worker count and expresses it as a percentage.

Regenerate plots from a saved CSV without running the factorisation again.

```sh
uv run benchmarks/plot.py benchmarks/results/experiment-01/threads_raw.csv
```
