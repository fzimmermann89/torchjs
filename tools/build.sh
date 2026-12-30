#!/usr/bin/env bash
# Prepare pinned sources and build the single-threaded worker from the repository root.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
npm run build:kernels
build=$(realpath -m "${BUILD_DIR:-.build}")
src=$build/torch-src
mkdir -p "$build"
checkout() {
    local dir=$1 repo=$2 rev=$3
    if [[ ! -d $dir/.git ]]; then
        git init -q "$dir"
        git -C "$dir" remote add origin "https://github.com/$repo.git"
    fi
    if ! git -C "$dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$dir" fetch --depth 1 origin "$rev"
        git -C "$dir" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$rev" ]] || {
        echo "Unexpected source revision in $dir. Use a fresh BUILD_DIR." >&2
        exit 1
    }
}
if [[ ! -x $build/env/bin/python ]]; then
    uv venv --seed --python 3.14 "$build/env"
fi
source "$build/env/bin/activate"
uv pip install --python "$build/env/bin/python" -r tools/build-constraints.txt pyodide-build==0.36.0 auditwheel-emscripten==0.2.5
python tools/fetch.py
checkout "$build/emsdk" emscripten-core/emsdk 8a318c8b9a41a21936328f0fdff3498d46b7b518
"$build/emsdk/emsdk" install 5.0.3
"$build/emsdk/emsdk" activate 5.0.3
source "$build/emsdk/emsdk_env.sh"
checkout "$src" pytorch/pytorch cf30153c4c131c8164ee7798e5022d810682e2cb
(
    cd "$src"
    git submodule update --init --jobs 8 --depth 1 third_party/{protobuf,fmt,pybind11,onnx,FP16,pocketfft,cpuinfo,FXdiv,flatbuffers,googletest,psimd,pthreadpool,sleef,benchmark,nlohmann,kineto,cpp-httplib,gloo}
    [[ -d third_party/eigen/Eigen ]] || python tools/optional_submodules.py checkout_eigen
    for patch in "$root"/patches/*.patch; do
        if ! git apply --reverse --check "$patch" 2>/dev/null; then
            git apply "$patch"
        fi
    done
)
unzip -p public/runtime/libopenblas-*.zip libopenblas.so > "$build/libopenblas.so"
bash tools/protoc.sh "$src" "$build/protoc"
bash tools/wheel.sh "$build"
bash tools/backend.sh "$build"
python tools/build.py
