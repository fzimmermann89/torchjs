"""Assemble the static lab and MR2 examples from locally built assets."""

import tarfile
import json
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import tempfile


if "MR2_SRC" in os.environ:
    mr2 = Path(os.environ["MR2_SRC"]) / "mr2"
else:
    temp = tempfile.TemporaryDirectory()
    with tarfile.open("upstream/mr2.tar.gz") as archive:
        archive.extractall(temp.name, filter="data")
    (mr2,) = Path(temp.name).glob("*/src/mr2")
out = Path("public")
(out / "runtime").mkdir(parents=True, exist_ok=True)
shutil.copytree("web", out, dirs_exist_ok=True)
for name in [
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
]:
    shutil.copy(Path("node_modules/pyodide") / name, out / "runtime")
subprocess.run(
    [
        "node_modules/.bin/esbuild",
        "backend/gpu.js",
        "--bundle",
        "--format=esm",
        "--external:node:*",
        "--external:webgpu",
        "--outfile=public/gpu.js",
    ],
    check=True,
)


assert (mr2 / "VERSION").exists(), mr2
with (
    ZipFile(out / "modules.zip", "w", ZIP_DEFLATED) as z,
    ZipFile(out / "core.zip", "w", ZIP_DEFLATED) as core,
):
    for path in mr2.rglob("*.py"):
        name = path.relative_to(mr2.parent)
        z.write(path, name)
    for name in json.loads(Path("tools/sources.json").read_text()):
        archive = core if name.startswith("functorch/") else z
        archive.write(Path("upstream") / name, name)
    z.writestr(
        "torchvision/transforms/__init__.py",
        "from .functional import InterpolationMode\n",
    )
    z.write(mr2 / "VERSION", "mr2/VERSION")
    for path in Path("python").rglob("*.py"):
        name = path.relative_to("python")
        archive = (
            core
            if name.parts[0]
            in ("native_backend.py", "training.py", "wasm_linalg.py", "pytorch_finufft")
            else z
        )
        archive.write(path, name)
    for line in Path("tools/requirements.txt").read_text().splitlines():
        name, version = line.split()[0].split("==")
        (wheel,) = Path("wheels").glob(f"{name}-{version}-*.whl")
        with ZipFile(wheel) as package:
            for file in package.namelist():
                if not file.endswith("/"):
                    archive = core if name == "filelock" else z
                    archive.writestr(file, package.read(file))
shutil.copy("data/brain.h5", out)

shutil.copy("data/README.md", out / "brain-source.md")
shutil.copy(mr2.parent.parent / "LICENSE", out / "MR2-LICENSE.txt")
weights = Path("models/modl-fastmri.f32")
if weights.exists():
    shutil.copy(weights, out)

# Only fetched by the upstream pytest runner.
root = mr2.parent.parent
with ZipFile(out / "tests.zip", "w", ZIP_DEFLATED) as z:
    for path in (root / "tests").rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            z.write(path, path.relative_to(root))
    z.write(root / "pyproject.toml", "pyproject.toml")
    with ZipFile(next(Path("wheels").glob("pypulseq-1.5.0.post2-*.whl"))) as seq:
        for name in seq.namelist():
            if not name.endswith("/"):
                z.writestr(name, seq.read(name))
