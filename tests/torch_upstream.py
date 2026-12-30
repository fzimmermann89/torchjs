"""Run PyTorch's own unmodified tests with unittest.

The host prepends ``paths = [...]``, a list of command line arguments. The script
emits one JSON record per line and raises if anything failed. See --help below.
"""

import argparse
import importlib
import json
import os
import sys
import traceback
import unittest
from collections import Counter

from pyodide.http import pyfetch
from pyodide_js import loadPackage

DEFAULT = (
    "test_torch test_autograd test_nn test_indexing test_view_ops test_shape_ops "
    "test_tensor_creation_ops test_reductions test_binary_ufuncs test_unary_ufuncs "
    "test_type_promotion test_sort_and_select test_complex test_linalg "
    "test_spectral_ops test_scatter_gather_ops test_segment_reductions test_ops"
).split()

parser = argparse.ArgumentParser("torch_upstream")
parser.add_argument("modules", nargs="*", help="modules in test/, such as test_nn")
parser.add_argument("-k", action="append", default=[], help="keep IDs with substring")
parser.add_argument("--device", help="only instantiate device tests for this device")
parser.add_argument("--shard", default="1/1", help="run part I/N of the selection")
parser.add_argument("--after", help="resume after this test ID, e.g. after a crash")
parser.add_argument("--max-failures", type=int, default=0, help="0 means no limit")
parser.add_argument("--list", action="store_true", help="only print the test IDs")
args = parser.parse_args(globals()["paths"])


def emit(label, **values):
    print(f"\n{label} {json.dumps(values, sort_keys=True)}", flush=True)


def reason(err):
    cause = err[1]
    while cause.__cause__ is not None and cause.__cause__ is not cause:
        cause = cause.__cause__
    return f"{type(cause).__name__}: {cause}"[:600]


class Result(unittest.TestResult):
    """Stream failures and give every started test exactly one outcome."""

    def __init__(self, selected):
        super().__init__()
        self.selected = selected
        self.totals = Counter()
        self.reasons = Counter()
        self.current = self.outcome = None

    def startTest(self, test):
        super().startTest(test)
        self.current, self.outcome = test.id(), None
        # A native abort ends the worker, so name the test before it runs.
        emit("Running", id=self.current)

    def stopTest(self, test):
        self.totals[self.outcome or "unknown"] += 1
        self.current = None
        super().stopTest(test)
        if self.testsRun % 100 == 0:
            self.summary("Progress")

    def problem(self, kind, test, err):
        emit("Failure", id=test.id(), kind=kind, reason=reason(err))
        if self.current is None:
            # Class and module fixtures fail outside a test.
            self.totals["fixture_error"] += 1
        elif self.outcome != "error":
            self.outcome = kind
        problems = len(self.failures) + len(self.errors)
        if args.max_failures and problems >= args.max_failures:
            self.stop()

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.problem("failed", test, err)

    def addError(self, test, err):
        super().addError(test, err)
        self.problem("error", test, err)

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err:
            failed = issubclass(err[0], test.failureException)
            self.problem("failed" if failed else "error", subtest, err)

    def addSkip(self, test, why):
        super().addSkip(test, why)
        self.reasons[why] += 1
        if self.current is None:
            self.totals["fixture_skipped"] += 1
        else:
            self.outcome = self.outcome or "skipped"

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcome = self.outcome or "xfailed"

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        emit("Failure", id=test.id(), kind="xpassed", reason="Unexpected success")
        self.outcome = self.outcome or "xpassed"

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcome = self.outcome or "passed"

    def summary(self, label):
        emit(
            label,
            selected=self.selected,
            started=self.testsRun,
            **self.totals,
        )


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


root = "/torch-tests"
if not os.path.exists(root + "/test"):
    await loadPackage(["setuptools", "scipy", "attrs"])
    response = await pyfetch("torch-tests.zip")
    if not response.ok:
        raise RuntimeError("Run tools/torch_tests.py to build torch-tests.zip")
    await response.unpack_archive(extract_dir=root, format="zip")
# The runtime modules live in the start directory, so keep it importable after chdir.
for path in (os.getcwd(), root + "/site", root + "/test"):
    if path not in sys.path:
        sys.path.insert(0, path)
os.chdir(root + "/test")
# The wheel omits functorch submodules that some tests import. Add the pinned
# originals behind the installed files, which keep precedence.
import functorch

if root + "/functorch" not in functorch.__path__:
    functorch.__path__.append(root + "/functorch")
if args.device:
    # This is PyTorch's own switch in common_device_type.py.
    os.environ["PYTORCH_TESTING_DEVICE_ONLY_FOR"] = args.device

loader = unittest.TestLoader()
tests, collection_errors = [], 0
for name in args.modules or DEFAULT:
    name = name.removeprefix("test/").removesuffix(".py").replace("/", ".")
    try:
        found = list(flatten(loader.loadTestsFromModule(importlib.import_module(name))))
    except (Exception, unittest.SkipTest) as error:
        collection_errors += 1
        err = (type(error), error, error.__traceback__)
        emit("Failure", id=name, kind="collection", reason=reason(err))
        traceback.print_exc(limit=-4)
        continue
    emit("Module", name=name, tests=len(found))
    tests += found
for error in loader.errors:
    collection_errors += 1
    emit("Failure", id="load_tests", kind="collection", reason=error[-600:])

collected = len(tests)
if args.k:
    tests = [test for test in tests if any(k in test.id() for k in args.k)]
index, shards = map(int, args.shard.split("/"))
if not 1 <= index <= shards:
    raise ValueError(f"Invalid shard {args.shard}")
tests = tests[len(tests) * (index - 1) // shards : len(tests) * index // shards]
if args.after:
    tests = tests[[test.id() for test in tests].index(args.after) + 1 :]
emit(
    "Collected",
    collected=collected,
    selected=len(tests),
    collection_errors=collection_errors,
)

if args.list:
    for test in tests:
        print(test.id())
    if collection_errors:
        raise RuntimeError(f"{collection_errors} collection errors")
else:
    result = Result(len(tests))
    unittest.TestSuite(tests).run(result)
    for why, count in result.reasons.most_common():
        emit("Skipped", count=count, reason=why[:300])
    result.summary("Results")
    if collection_errors or not result.wasSuccessful():
        raise RuntimeError("PyTorch tests failed, see the Failure records above")
    if not tests:
        raise RuntimeError("No tests selected")
