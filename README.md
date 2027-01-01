# Doolittle factorisation

Factor a random square matrix into **A = LU** without pivoting. Choose a
sequential C++20 implementation, threads, local processes, MPI or CUDA. The
Python benchmark runner compares the implementations and saves CSVs and
PNG graphs automatically.

Run all commands from the **repository root** in a Unix-like shell.

## Prerequisites

- **C++ executables** require CMake 3.20+, a C++20 compiler and standard
  library, and Open MPI with its development files and `mpirun`. The build
  requires Open MPI even if you only plan to run the sequential executable.
- **CUDA executable (optional)** requires the NVIDIA CUDA Toolkit (`nvcc`)
  and a compatible GPU. When `nvcc` is not found, CMake skips `build/cuda`
  automatically.
- **Benchmarks and graphs** also require Python 3.10+ and Matplotlib.

## Build and run

Build all available executables in Release mode and time a 256 × 256 matrix.

```sh
./rebuild.sh
./build/sequential 256
```

By default, C++ picks a random seed and prints only the factorisation time
in seconds. To compare all methods on the **same matrix** and check
the result, use the same size and seed in each command.

```sh
./build/sequential 256 --seed 13 --frobenius
./build/threads 256 2 --seed 13 --frobenius
./build/processes 256 2 --seed 13 --frobenius
mpirun -n 2 ./build/mpi 256 --seed 13 --frobenius
./build/cuda 256 2 --seed 13 --frobenius
```

| Argument | Meaning |
| --- | --- |
| `256` | Matrix dimension N. C++ draws N × N entries uniformly from [−100, 100). |
| `2` after the dimension | Total threads, local processes (including the calling thread or parent process), or CUDA thread blocks (256 threads per block). |
| `mpirun -n 2` | Start two MPI ranks. Rank zero generates the matrix and broadcasts it. |
| `--seed 13` | Reproduce the input on the same build. Any unsigned decimal seed, including zero, is valid. |
| `--frobenius` | Compute and print the Frobenius norm of LU − A after timing. |

Both flags are optional and can appear in either order after the positional
arguments. Matrix generation and verification are excluded from the timer.

## Run benchmarks

Build the C++ executables first with `./rebuild.sh`.

### Set up Python

If your Python environment already has Matplotlib 3.8 or later in the 3.x
series, skip to [the small comparison](#try-a-small-comparison).

Otherwise, create a virtual environment and install Matplotlib with pip.
On Debian or Ubuntu, you may need to install `python3-venv` first.

```sh
python3 -m venv build/venv
. build/venv/bin/activate
python3 -m pip install 'matplotlib>=3.8,<4'
python3 benchmarks/benchmark.py --help
```

In each new shell, run `. build/venv/bin/activate` to reuse this environment.

### Automated benchmark wrapper (`run_benchmarks.sh`)

To rebuild the project and run both the bundled suite (`N = 100..1600`, saved
to `benchmarks/results/full/`) and the full-scale report suite (`N = 500..4550`,
saved to `benchmarks/results/full-4550/`), use the root-level wrapper script:

```sh
./run_benchmarks.sh
```

The script automatically probes whether a compatible CUDA GPU is available
(skipping `cuda` if `build/cuda` was not built or no working GPU is detected)
and limits MPI worker counts to the logical CPU slots supported by Open MPI.
It also detects `build/venv/bin/python3` when the virtual environment is not
activated.

| Flag | Effect |
| --- | --- |
| `--no-cuda` | Skip CUDA benchmarks even if a compatible GPU is present. |
| `--bundled-only` | Run only the bundled suite (`N = 100..1600`). |
| `--large-only` | Run only the full-scale suite (`N = 500..4550`). |
| `-h`, `--help` | Show usage information. |

### Example of benchmark usage

```sh
python3 benchmarks/benchmark.py \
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
python3 benchmarks/benchmark.py \
    --threads benchmarks/configs/parallel.json \
    --output benchmarks/results/threads-only
```

**Selected methods** — compare threads and local processes against the same
sequential baseline. Both parallel methods use the same config.

```sh
python3 benchmarks/benchmark.py \
    --sequential benchmarks/configs/baseline.json \
    --threads benchmarks/configs/parallel.json \
    --processes benchmarks/configs/parallel.json \
    --output benchmarks/results/local-comparison
```

**MPI with a baseline** — the runner launches `mpirun` for each rank count.

```sh
python3 benchmarks/benchmark.py \
    --sequential benchmarks/configs/baseline.json \
    --mpi benchmarks/configs/parallel.json \
    --output benchmarks/results/mpi-comparison
```

**CUDA with a baseline** — each value in `workers` sets the number of GPU
thread blocks (256 threads per block).

```sh
python3 benchmarks/benchmark.py \
    --sequential benchmarks/configs/baseline.json \
    --cuda benchmarks/configs/parallel.json \
    --output benchmarks/results/cuda-comparison
```

**Full benchmark** — run sequential, threads, processes, MPI and (when built
and a compatible GPU is available) CUDA in that order.

```sh
python3 benchmarks/benchmark.py --full --output benchmarks/results/full
```

The bundled configs cover 16 dimensions from 100 to 1600 in steps of 100,
five repetitions and 1, 2, 4, 8 and 16 workers per parallel method. A full
run collects **1,680 measurements** when CUDA is available (**1,280**
without CUDA). If Open MPI reports too few slots, use a custom parallel
config with fewer workers and pass it to `--mpi` (or run `./run_benchmarks.sh`,
which adjusts MPI worker counts automatically).

### Configure a comparison

- `--sequential` takes a config with `matrix_sizes` and `runs_per_size`.
- `--threads`, `--processes`, `--mpi` and `--cuda` also require a `workers`
  list (for `--cuda`, each value sets the number of GPU thread blocks).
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
run_benchmarks.sh    Automated benchmark runner with CUDA and MPI detection
apps/                One <method>_main.cpp entry point per executable
include/             C++ headers
src/                 LU algorithms, matrix operations and CLI helpers
benchmarks/
    benchmark.py     Command-line runner for measurements, CSVs and PNGs
    plot.py          Plotting module used by benchmark.py
    configs/         Baseline and parallel JSON configs
    results/         Local CSVs and PNG graphs, ignored by Git
```