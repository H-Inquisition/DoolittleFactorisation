#!/bin/sh
set -eu

cd "$(dirname "$0")"
mkdir -p build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
