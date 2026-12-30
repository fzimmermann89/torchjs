"""Run the pinned upstream suite or the pytest arguments supplied by run.mjs."""

import json
from collections import Counter

from pyodide_js import loadPackage
from pyodide.http import pyfetch

await loadPackage("pytest")
await (await pyfetch("tests.zip")).unpack_archive()
import pytest
import torch


def emit(label, **values):
    # Start on a fresh line even when pytest has printed partial progress.
    print(f"\n{label} {json.dumps(values, sort_keys=True)}", flush=True)


def failure(report, phase, cuda=False):
    # Keep a short reason even if a later test terminates the worker.
    crash = getattr(report.longrepr, "reprcrash", None)
    reason = crash.message if crash else str(report.longrepr)
    emit(
        "Failure",
        nodeid=report.nodeid,
        phase=phase,
        cuda=cuda,
        reason=reason.partition("\n")[0][:240],
    )


class Progress:
    """Count each selected test once, with separate totals for the CUDA marker."""

    def __init__(self):
        self.cuda = set()
        self.selected = self.deselected = self.collection_errors = 0
        keys = (
            "called",
            "finished",
            "passed",
            "failed",
            "error",
            "skipped",
            "xfailed",
            "xpassed",
        )
        self.totals = Counter(dict.fromkeys(keys, 0))
        self.cuda_totals = self.totals.copy()
        self.reasons = Counter()
        self.outcome = None

    def pytest_deselected(self, items):
        self.deselected += len(items)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors += 1
            failure(report, "collection")
        elif report.skipped:
            self.reasons["collection", report.longrepr[2]] += 1

    def pytest_collection_finish(self, session):
        self.selected = len(session.items)
        self.cuda = {
            item.nodeid for item in session.items if item.get_closest_marker("cuda")
        }
        emit(
            "Collected",
            selected=self.selected,
            cuda=len(self.cuda),
            deselected=self.deselected,
            cuda_available=torch.cuda.is_available(),
        )

    def pytest_runtest_logstart(self, nodeid, location):
        self.outcome = None

    def pytest_runtest_logreport(self, report):
        cuda = report.nodeid in self.cuda
        if report.when == "call":
            self.count("called", cuda)
        if report.failed:
            failure(report, report.when, cuda)
            self.outcome = "failed" if report.when == "call" else "error"
        elif report.skipped and self.outcome not in ("failed", "error"):
            self.outcome = "xfailed" if hasattr(report, "wasxfail") else "skipped"
            if self.outcome == "skipped":
                self.reasons["cuda" if cuda else "other", report.longrepr[2]] += 1
        elif report.passed and report.when == "call":
            self.outcome = "xpassed" if hasattr(report, "wasxfail") else "passed"

    def count(self, key, cuda):
        self.totals[key] += 1
        if cuda:
            self.cuda_totals[key] += 1

    def pytest_runtest_logfinish(self, nodeid, location):
        if self.outcome is None:
            return
        cuda = nodeid in self.cuda
        self.count(self.outcome, cuda)
        self.count("finished", cuda)
        if self.totals["finished"] % 100 == 0:
            self.summary("Progress")

    def summary(self, label):
        emit(
            label,
            total=dict(self.totals, selected=self.selected),
            cuda=dict(self.cuda_totals, selected=len(self.cuda)),
            deselected=self.deselected,
            collection_errors=self.collection_errors,
        )

    def pytest_sessionfinish(self, session, exitstatus):
        for (group, reason), count in self.reasons.most_common():
            emit("Skipped", group=group, count=count, reason=reason)
        self.summary("Results")


# MR2 filters the equivalent FutureWarning. This wheel uses DeprecationWarning.
jit_warning = "ignore:`torch.jit.script` is not supported in Python 3.14+:DeprecationWarning:torch.jit._script"
progress = Progress()
code = pytest.main(
    ["--tb=line", "-q", "--maxfail=10", "-W", jit_warning, *paths], plugins=[progress]
)
if code:
    raise RuntimeError(f"pytest exited with code {code}")
