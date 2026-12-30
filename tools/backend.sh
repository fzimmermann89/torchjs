#!/usr/bin/env bash
# Link the WebGPU ATen extension against the same PyTorch build used by Pyodide.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
build=$(realpath "${1:-.build}")
src=$build/torch-src
mkdir -p "$build/native"
cd "$build/native"
unzip -p "$build"/raw/torch-*.whl torch/_C.so > _C.so
em++ -std=c++20 -O2 -DNDEBUG -fvisibility=hidden -fvisibility-inlines-hidden \
    -Wl,-Bsymbolic -fwasm-exceptions -sSIDE_MODULE=1 \
    -I"$src" -I"$src/build/aten/src" -I"$src/build" -I"$src/aten/src" \
    -I"$src/torch/csrc/api/include" "$root/backend/aten.cpp" \
    -Wl,-rpath,/lib/python3.14/site-packages/torch _C.so -o "$root/public/native.so"
