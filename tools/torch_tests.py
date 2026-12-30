"""Pack PyTorch's unmodified test directory and its pure Python dependencies for the browser.

The browser wheel omits most of functorch, so its sources at the same revision are included.
"""

import hashlib
import io
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

REVISION = "cf30153c4c131c8164ee7798e5022d810682e2cb"
FILES = "https://files.pythonhosted.org/packages/"
# (URL, sha256). These are the genuine packages imported by PyTorch's tests.
WHEELS = (
    (
        "27/fb/deeefea1ea549273817ca7bed3db2f39cc238a75a745a20e3651619f7335/expecttest-0.3.0-py3-none-any.whl",
        "60f88103086e1754240b42175f622be83b6ffeac419434691ee5a5be819d0544",
    ),
    (
        "e9/55/fa5607e4a4af96dfa0e7efd81bbd130735cedd21aac70b25e06191bff92f/hypothesis-6.148.7-py3-none-any.whl",
        "94dbd58ebf259afa3bafb1d3bf5761ac1bde6f1477de494798cbf7960aabbdee",
    ),
    (
        "32/46/9cb0e58b2deb7f82b84065f37f3bffeb12413f947f9388e4cac22c4621ce/sortedcontainers-2.4.0-py2.py3-none-any.whl",
        "a163dcaede0f1c021485e957a39245190e74249897e2ae4b2aa38595db237ee0",
    ),
    (
        "98/67/9a25620cfe8714d1cbc824dfa137726f51c3f96907d03481d59dc4b9a826/filelock-4.7.0-py3-none-any.whl",
        "4683ff145006a0a568ae9ebcacedab5b7c36974ff1852beb8d24eb543b68769b",
    ),
)

if len(sys.argv) not in (2, 3):
    sys.exit("usage: torch_tests.py TORCH_SOURCE [OUTPUT]")
source = Path(sys.argv[1])
output = Path(sys.argv[2] if len(sys.argv) == 3 else "public/torch-tests.zip")

# Archive the commit, so local edits in the build tree cannot reach the tests.
archive = subprocess.run(
    [
        "git",
        "-C",
        source,
        "archive",
        "--format=zip",
        REVISION,
        "test",
        "functorch",
        "LICENSE",
    ],
    check=True,
    stdout=subprocess.PIPE,
).stdout

partial = output.with_suffix(".tmp")
with ZipFile(partial, "w", ZIP_DEFLATED) as dst:
    with ZipFile(io.BytesIO(archive)) as src:
        for path in src.namelist():
            if not path.endswith("/"):
                dst.writestr(path, src.read(path))
    for url, digest in WHEELS:
        data = urlopen(FILES + url).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(url)
        with ZipFile(io.BytesIO(data)) as src:
            for path in src.namelist():
                dst.writestr("site/" + path, src.read(path))
partial.replace(output)
print(f"{output}: {output.stat().st_size / 1e6:.1f} MB")
