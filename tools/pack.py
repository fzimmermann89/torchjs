"""Keep the files needed for import and rebuild the wheel's RECORD."""

import csv
import hashlib
import io
import sys
from base64 import urlsafe_b64encode
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

build = Path(sys.argv[1])
(raw,) = (build / "raw").glob("torch-*.whl")
output = build / "pruned" / raw.name
output.parent.mkdir(exist_ok=True)
exclude = (
    "caffe2/",
    "functorch/",
    "torch/bin/",
    "torch/include/",
    "torch/lib/",
    "torch/share/",
    "torch/test/",
)
rows = io.StringIO()
record = csv.writer(rows)
with ZipFile(raw) as src, ZipFile(output, "w", ZIP_DEFLATED) as dst:
    (manifest,) = [p for p in src.namelist() if p.endswith(".dist-info/RECORD")]
    for path in src.namelist():
        if (
            path == manifest
            or path.startswith(exclude)
            or path.endswith(("/", ".o", ".a"))
        ):
            continue
        data = src.read(path)
        digest = urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        record.writerow([path, "sha256=" + digest, len(data)])
        dst.writestr(path, data)
    record.writerow([manifest, "", ""])
    dst.writestr(manifest, rows.getvalue())
