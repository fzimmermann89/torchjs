"""Browser worker adapters for file parsing and single-threaded I/O."""

import inspect
import sys
from concurrent import futures
from functools import partial, wraps

from ismrmrd.xsd import pyxb_compat
from tqdm import tqdm
from xsdata.formats.dataclass.context import XmlContext
from xsdata.formats.dataclass.parsers import XmlParser


class InlineExecutor(futures.Executor):
    """Run submitted jobs synchronously on single-threaded Pyodide."""

    def __init__(
        self, max_workers=None, thread_name_prefix="", initializer=None, initargs=()
    ):
        if max_workers is not None and max_workers <= 0:
            raise ValueError("max_workers must be positive")
        self._closed = False
        self._initializer = initializer
        self._initargs = initargs

    def submit(self, fn, /, *args, **kwargs):
        if self._closed:
            raise RuntimeError("Cannot schedule jobs after shutdown")
        future = futures.Future()
        future.set_running_or_notify_cancel()
        try:
            if self._initializer is not None:
                self._initializer(*self._initargs)
                self._initializer = None
            result = fn(*args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - Future.result re-raises it.
            future.set_exception(error)
        else:
            future.set_result(result)
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        self._closed = True


def _single_process_loader():
    """Preserve sampling, batching and collation inside the browser worker."""
    from torch.utils.data import DataLoader

    init = DataLoader.__init__
    signature = inspect.signature(init)

    @wraps(init)
    def initialize(self, *args, **kwargs):
        options = signature.bind(self, *args, **kwargs)
        params = options.arguments
        if params.get("num_workers", 0) > 0:
            if (
                any(
                    params.get(k) is not None
                    for k in (
                        "worker_init_fn",
                        "multiprocessing_context",
                        "prefetch_factor",
                    )
                )
                or params.get("persistent_workers")
                or params.get("timeout")
            ):
                raise NotImplementedError(
                    "This browser cannot run DataLoader subprocesses"
                )
            params["num_workers"] = 0
        init(*options.args, **options.kwargs)

    DataLoader.__init__ = initialize


def install():
    if sys.platform == "emscripten" and not sys._emscripten_info.pthreads:
        # The worker cannot create OS threads, even for progress monitoring.
        _single_process_loader()
        tqdm.monitor_interval = 0
        futures.ThreadPoolExecutor = InlineExecutor
    # Keep ISMRMRD's parser configuration and a fresh parser per document.
    # Only the dataclass field bindings are shared, never parsed headers.
    pyxb_compat.XmlParser = partial(XmlParser, context=XmlContext())
