#!/bin/sh
set -eu

cd "$(dirname "$0")"

SKIP_CUDA=0
RUN_BUNDLED=1
RUN_LARGE=1

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-cuda)
            SKIP_CUDA=1
            ;;
        --bundled-only)
            RUN_BUNDLED=1
            RUN_LARGE=0
            ;;
        --large-only)
            RUN_BUNDLED=0
            RUN_LARGE=1
            ;;
        -h|--help)
            cat << 'USAGE'
Usage: ./run_benchmarks.sh [--no-cuda] [--bundled-only | --large-only]

Options:
  --no-cuda       Skip CUDA benchmarks even if a compatible GPU is available
  --bundled-only  Run only the bundled suite (N = 100..1600)
  --large-only    Run only the full-scale report suite (N = 500..4550)
  -h, --help      Show this help message
USAGE
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Run '$0 --help' for usage." >&2
            exit 1
            ;;
    esac
    shift
done

./rebuild.sh

if python3 -c "import matplotlib" >/dev/null 2>&1; then
    PYTHON="python3"
elif [ -x build/venv/bin/python3 ] && build/venv/bin/python3 -c "import matplotlib" >/dev/null 2>&1; then
    PYTHON="build/venv/bin/python3"
else
    echo "Error: Python 3 with matplotlib is required (see README.md)." >&2
    exit 1
fi

# Detect whether a working, compatible CUDA GPU is available
USE_CUDA=0
if [ "$SKIP_CUDA" -eq 1 ]; then
    echo "CUDA disabled via --no-cuda -> skipping cuda benchmarks"
elif [ ! -x ./build/cuda ]; then
    echo "build/cuda not built (nvcc not found) -> skipping cuda benchmarks"
elif ./build/cuda 32 1 --frobenius --seed 1 >/dev/null 2>&1; then
    USE_CUDA=1
    echo "Compatible CUDA GPU detected -> including cuda benchmarks"
else
    echo "No compatible CUDA GPU detected -> skipping cuda benchmarks"
fi

# Detect which MPI worker counts fit available logical CPUs
MPI_WORKERS=""
for w in 1 2 4 8 16; do
    if mpirun --use-hwthread-cpus -n "$w" ./build/mpi 16 --frobenius --seed 1 >/dev/null 2>&1; then
        if [ -z "$MPI_WORKERS" ]; then
            MPI_WORKERS="$w"
        else
            MPI_WORKERS="$MPI_WORKERS, $w"
        fi
    fi
done

if [ -z "$MPI_WORKERS" ]; then
    echo "Error: Open MPI preflight check failed even for 1 process." >&2
    exit 1
fi
echo "Open MPI worker counts supported on this machine: [$MPI_WORKERS]"

CFG_DIR="benchmarks/results/_configs"
mkdir -p "$CFG_DIR"

cat > "$CFG_DIR/preflight_base.json" << 'EOF'
{
    "matrix_sizes": [64],
    "runs_per_size": 2
}
EOF

cat > "$CFG_DIR/preflight_par.json" << EOF
{
    "matrix_sizes": [64],
    "workers": [$MPI_WORKERS],
    "runs_per_size": 2
}
EOF

cat > "$CFG_DIR/bundled_mpi.json" << EOF
{
    "matrix_sizes": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600],
    "workers": [$MPI_WORKERS],
    "runs_per_size": 5
}
EOF

cat > "$CFG_DIR/large_baseline.json" << 'EOF'
{
    "matrix_sizes": [500, 1000, 1500, 2000, 2500, 3200, 3900, 4550],
    "runs_per_size": 5
}
EOF

cat > "$CFG_DIR/large_parallel.json" << 'EOF'
{
    "matrix_sizes": [500, 1000, 1500, 2000, 2500, 3200, 3900, 4550],
    "workers": [1, 2, 4, 8, 16],
    "runs_per_size": 5
}
EOF

cat > "$CFG_DIR/large_mpi.json" << EOF
{
    "matrix_sizes": [500, 1000, 1500, 2000, 2500, 3200, 3900, 4550],
    "workers": [$MPI_WORKERS],
    "runs_per_size": 5
}
EOF

run_suite() {
    base_cfg=$1
    par_cfg=$2
    mpi_cfg=$3
    out_dir=$4
    log_file=$5

    set -- \
        --sequential "$base_cfg" \
        --threads "$par_cfg" \
        --processes "$par_cfg" \
        --mpi "$mpi_cfg"

    if [ "$USE_CUDA" -eq 1 ]; then
        set -- "$@" --cuda "$par_cfg"
    fi
    set -- "$@" --output "$out_dir"

    if [ -n "$log_file" ]; then
        status_file=$(mktemp)
        {
            "$PYTHON" benchmarks/benchmark.py "$@" 2>&1
            echo $? > "$status_file"
        } | tee "$log_file"
        rc=$(cat "$status_file")
        rm -f "$status_file"
        return "$rc"
    else
        "$PYTHON" benchmarks/benchmark.py "$@" >/dev/null
    fi
}

# 0. Quick preflight check
rm -rf benchmarks/results/_preflight
run_suite \
    "$CFG_DIR/preflight_base.json" \
    "$CFG_DIR/preflight_par.json" \
    "$CFG_DIR/preflight_par.json" \
    "benchmarks/results/_preflight" \
    ""
rm -rf benchmarks/results/_preflight
echo "=== PREFLIGHT OK - STARTING BENCHMARKS ($(date)) ==="

# 1. Stage 1: bundled sizes (100..1600, 5 runs)
if [ "$RUN_BUNDLED" -eq 1 ]; then
    rm -rf benchmarks/results/full
    mkdir -p benchmarks/results/full
    run_suite \
        "benchmarks/configs/baseline.json" \
        "benchmarks/configs/parallel.json" \
        "$CFG_DIR/bundled_mpi.json" \
        "benchmarks/results/full" \
        "benchmarks/results/full/benchmark.log"
    echo "=== STAGE 1 (100..1600) FINISHED ($(date)) ==="
fi

# 2. Stage 2: full-scale report sizes (500..4550, 5 runs)
if [ "$RUN_LARGE" -eq 1 ]; then
    rm -rf benchmarks/results/full-4550
    mkdir -p benchmarks/results/full-4550
    run_suite \
        "$CFG_DIR/large_baseline.json" \
        "$CFG_DIR/large_parallel.json" \
        "$CFG_DIR/large_mpi.json" \
        "benchmarks/results/full-4550" \
        "benchmarks/results/full-4550/benchmark.log"
    echo "=== STAGE 2 (500..4550) FINISHED ($(date)) ==="
fi

echo "=== ALL BENCHMARKS COMPLETED ($(date)) ==="
