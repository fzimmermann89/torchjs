#!/usr/bin/env bash
# Cross-compile PyTorch and package its Wasm extension and LAPACK dependency.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
build=$(realpath "${1:?expected a build directory}")
source_dir=$build/torch-src
export PYODIDE_XBUILDENV_PATH="$build/xbuildenv"
export DEFAULT_CROSS_BUILD_ENV_URL=https://github.com/pyodide/pyodide/releases/download/314.0.2/xbuildenv-314.0.2.tar.bz2
export PYTORCH_HOST_PROTOC=${PYTORCH_HOST_PROTOC:-$build/protoc/bin/protoc}
export PYODIDE_LAPACK_LIBRARY="$build/libopenblas.so"
export PYTORCH_VERSION=2.13.0+webgpu.1
export MAX_JOBS=${MAX_JOBS:-8}
export CMAKE_PROJECT_INCLUDE_BEFORE="$root/tools/cmake/pyodide_project_include_before.cmake"
export SOURCE_DATE_EPOCH=$(git -C "$source_dir" show -s --format=%ct HEAD)
export PYODIDE_PYTHON_INCLUDE_DIR="$(pyodide config get python_include_dir)"
export ATEN_THREADING=NATIVE
export BLAS=Eigen
export BUILD_BINARY=0
export BUILD_CAFFE2=0
export BUILD_CAFFE2_OPS=0
export BUILD_CUSTOM_PROTOBUF=1
export BUILD_FUNCTORCH=0
export BUILD_LAZY_TS_BACKEND=0
export BUILD_SHARED_LIBS=0
export BUILD_TEST=0
export CMAKE_BUILD_TYPE=Release
export CMAKE_GENERATOR=Ninja
export CMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
export CMAKE_POSITION_INDEPENDENT_CODE=ON
export CMAKE_C_STANDARD=17
export CMAKE_CXX_STANDARD=20
export MAX_JOBS
export PIP_CONSTRAINT="$root/tools/build-constraints.txt"
export PYTHONHASHSEED=0
export PYTORCH_BUILD_NUMBER=1
export PYTORCH_BUILD_VERSION="$PYTORCH_VERSION"
export USE_BLAS=1
export USE_CUDA=0
export USE_DISTRIBUTED=0
export USE_EIGEN_FOR_BLAS=1
export USE_EXCEPTION_PTR=1
export USE_FBGEMM=0
export USE_FFMPEG=0
export USE_GFLAGS=0
export USE_GLOO=0
export USE_GLOG=0
export USE_ITT=0
export USE_KINETO=0
export USE_LEVELDB=0
export USE_LMDB=0
export USE_MKLDNN=0
export USE_MKL=0
export USE_MPI=0
export USE_NCCL=0
export USE_NNPACK=0
export USE_NUMA=0
export USE_NUMPY=1
export USE_OPENCL=0
export USE_OPENCV=0
export USE_OPENMP=0
export USE_PYTORCH_QNNPACK=0
export USE_QNNPACK=0
export USE_ROCM=0
export USE_TBB=0
export USE_TENSORPIPE=0
export USE_TENSORRT=0
export USE_VULKAN=0
export USE_XNNPACK=0
export USE_ZMQ=0
export USE_ZSTD=0
cd "$source_dir"
if [[ -f build/CMakeCache.txt ]]; then
    sed -i "s|^CMAKE_MAKE_PROGRAM:FILEPATH=.*|CMAKE_MAKE_PROGRAM:FILEPATH=$(command -v ninja)|" build/CMakeCache.txt
fi
pyodide build --skip-emscripten-install --exports=whole_archive --outdir "$build/raw"
cd "$root"
python tools/pack.py "$build"
mkdir -p "$build/lapack" "$build/repaired"
cp "$build/libopenblas.so" "$build/lapack/"
pyodide auditwheel repair "$build"/pruned/torch-*.whl --libdir "$build/lapack" --output-dir "$build/repaired"
wheel=("$build"/repaired/torch-*.whl)
cp "$wheel" public/runtime/
printf '"%s"\n' "$(basename "$wheel")" > public/runtime/torch.json
