"""Download checksum-pinned Python sources, Pyodide packages and wheels for the browser build."""

from pathlib import Path
import hashlib, json, concurrent.futures, subprocess, sys


root = Path("node_modules/pyodide")
lock = json.loads((root / "pyodide-lock.json").read_text())
version = json.loads((root / "package.json").read_text())["version"]
cdn = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/"
packages = {}


def include(name):
    if name in packages:
        return
    p = packages[name] = lock["packages"][name]
    for dep in p["depends"]:
        include(dep)


for name in [
    "matplotlib",
    "scipy",
    "typing-extensions",
    "h5py",
    "pywavelets",
    "sympy",
    "networkx",
    "fsspec",
    "jinja2",
    "requests",
    "setuptools",
    "libopenblas",
    "pytest",
    "attrs",
]:
    include(name)


packages["demo"] = {
    "file_name": "brain.h5",
    "directory": "data",
    "url": "https://raw.githubusercontent.com/fzimmermann89/mrapp/3648a2f86bea7fa0be65463c8ee86d0585cb177e/app/public/demo/brain.h5",
    "sha256": "2923c1ff2553c43956df42ec70943d0a253b82e5c0dc77b30f4f173a855cfc48",
}
packages["mr2"] = {
    "file_name": "mr2.tar.gz",
    "directory": "upstream",
    "url": "https://codeload.github.com/fzimmermann89/mr2/tar.gz/f33a75c70296aeeb6e31fa40252a78474d1354c4",
    "sha256": "9bf93a6825d1f1d753b3a50e90afe78e59b77477a2d4e4548a251c33a6f5912a",
}
# The Pyodide wheel omits the public functorch re-exports. Match its source revision.
for path, digest in json.loads(Path("tools/sources.json").read_text()).items():
    package, name = path.split("/", 1)
    if package == "functorch":
        base = "https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/"
    else:
        base = "https://raw.githubusercontent.com/pytorch/vision/v0.24.1/"
    packages[path] = {
        "file_name": path,
        "url": base + ("LICENSE" if name == "LICENSE" else path),
        "sha256": digest,
        "directory": "upstream",
    }


def download(p):
    name = p["file_name"]
    dest = Path(p.get("directory", "public/runtime")) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == p["sha256"]:
        return
    pending = dest.with_name(dest.name + ".part")
    try:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "-o",
                str(pending),
                p.get("url", cdn + name),
            ],
            check=True,
        )
        if hashlib.sha256(pending.read_bytes()).hexdigest() != p["sha256"]:
            raise ValueError(name)
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)


Path("public/runtime").mkdir(parents=True, exist_ok=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    list(pool.map(download, packages.values()))


subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--only-binary=:all:",
        "--no-deps",
        "--require-hashes",
        "-r",
        "tools/requirements.txt",
        "-r",
        "tests/requirements.txt",
        "-d",
        "wheels",
    ],
    check=True,
)
