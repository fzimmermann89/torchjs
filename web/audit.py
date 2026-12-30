"""Report module import coverage. Successful imports do not imply correct execution."""

from collections import defaultdict
from pathlib import Path
import importlib
import mr2

failures = defaultdict(list)
paths = sorted(Path(mr2.__file__).parent.rglob("*.py"))
for path in paths:
    name = ".".join(
        path.relative_to(Path(mr2.__file__).parent.parent).with_suffix("").parts
    )
    if name.endswith(".__init__"):
        name = name.removesuffix(".__init__")
    try:
        importlib.import_module(name)
    except Exception as error:
        failures[str(error)].append(name)
print(
    len(paths) - sum(map(len, failures.values())), "of", len(paths), "modules imported"
)
for message, names in sorted(failures.items(), key=lambda entry: -len(entry[1])):
    print(len(names), message, names[0])
