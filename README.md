# Doolittle factorisation

C++ and Rust implementations of Doolittle’s LU decomposition without pivoting.
Both support sequential, threaded and MPI execution.
C++ also supports local processes using `fork()` and shared memory.

## Project layout

```text
├── cpp/
│   ├── CMakeLists.txt
│   ├── rebuild.sh              Release build script
│   ├── include/                Headers for the CLI, matrices and LU routines
│   └── src/                    Source files
├── rust/
│   ├── Cargo.toml
│   ├── src/main.rs
│   └── functionality/src/      Source files
└── benchmarks/                 Reserved for benchmark scripts
    └── results/
```

## Requirements

**Both implementations**

- MPI development files and `mpirun`

**C++**

- Unix-like system
- CMake 3.20+
- C++20 compiler

**Rust**

- Rust and Cargo with edition 2024 support
- libclang

## Build and run

Run from the repository root. The examples use a 256 × 256 matrix and two threads or processes for parallel runs.

```sh
# C++
./cpp/rebuild.sh
./cpp/build/sequential 256
./cpp/build/threads 256 2
./cpp/build/processes 256 2
mpirun -n 2 ./cpp/build/mpi 256

# Rust
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/DoolittleFactorisation seq 256
./rust/target/release/DoolittleFactorisation threads 256 2
mpirun -n 2 ./rust/target/release/DoolittleFactorisation mpi 256
```

