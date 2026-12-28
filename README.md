# Doolittle factorisation

Sequential, threaded and multi-process LU decomposition in C++ and Rust.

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
└── benchmarks/                 Benchmark scripts
    └── results/
```

## Requirements

**C++**

- [ ] Unix-like system
- [ ] CMake 3.20+
- [ ] C++20 compiler

**Rust**

- [ ] Rust and Cargo with edition 2024 support
- [ ] libclang
- [ ] MPI development files and `mpirun`

## Build and run

Run from the repository root. The examples use a 256 × 256 matrix and two threads or processes for parallel runs.

```sh
# C++
./cpp/rebuild.sh
./cpp/build/sequential 256
./cpp/build/threads 256 2
./cpp/build/processes 256 2

# Rust
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/DoolittleFactorisation seq 256
./rust/target/release/DoolittleFactorisation threads 256 2
mpirun -n 2 ./rust/target/release/DoolittleFactorisation mpi 256
```
