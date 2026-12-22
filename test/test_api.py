"""Tests for the Python API surface: validation, nesting rules, pickling, and ergonomics."""

import copy
import decimal
import enum
import fractions
import importlib.metadata
import inspect
import json
import math
import operator
import os
import pickle
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import Any, ClassVar, Self, override

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import fast_feature_transform
from fast_feature_transform import (
    BaseNEncoder,
    Binarizer,
    BinaryEncoder,
    Cast,
    CatBoostEncoder,
    CountEncoder,
    EngineError,
    GroupAgg,
    HashingEncoder,
    HelmertEncoder,
    JamesSteinEncoder,
    KBinsDiscretizer,
    LabelEncoder,
    MaxAbsScaler,
    MEstimateEncoder,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    Pipeline,
    PolynomialFeatures,
    PowerTransformer,
    QuantileEncoder,
    QuantileTransformer,
    RobustScaler,
    Select,
    SplineTransformer,
    StandardScaler,
    SummaryEncoder,
    TargetEncoder,
    Transformer,
    WOEEncoder,
    _core,
    parquet_to_memmap,
)
from fast_feature_transform.transformers import _fit_engine, _output_directory
from helpers import NAME_KIND_IDS, NAME_KINDS

# LabelEncoder numbers the sorted categories from 1: desk 1, mob 2, tab 3.
MOB_INDEX: int = 2


@pytest.fixture
def train_files(tmp_path: Path) -> list[str]:
    """Write one Parquet file with two row groups.

    Args:
        tmp_path: pytest-provided temporary directory.

    Returns:
        Paths of the written Parquet files.

    """
    table: pa.Table = pa.table(
        {"device": ["mob", "desk", "mob", "tab"], "source": ["a", "b", "a", "a"], "price": [1.0, 2.0, 3.0, 4.0]}
    )
    path: Path = tmp_path / "train.parquet"
    pq.write_table(table, path, row_group_size=2)
    return [str(path)]


def _nested() -> Pipeline:
    return Pipeline(
        [
            ("features", Pipeline([("select", Select(columns=["device", "source"]))])),
            ("encode", LabelEncoder(columns=["device", "source"])),
        ]
    )


def test_package_exports_the_public_api() -> None:
    assert fast_feature_transform.__all__ == [
        "BackwardDifferenceEncoder",
        "BaseNEncoder",
        "Binarizer",
        "BinaryEncoder",
        "Cast",
        "CatBoostEncoder",
        "CountEncoder",
        "EngineError",
        "GrayEncoder",
        "GroupAgg",
        "HashingEncoder",
        "HelmertEncoder",
        "JamesSteinEncoder",
        "KBinsDiscretizer",
        "LabelEncoder",
        "LeaveOneOutEncoder",
        "MEstimateEncoder",
        "MaxAbsScaler",
        "MinMaxScaler",
        "Normalizer",
        "OneHotEncoder",
        "OrdinalEncoder",
        "Pipeline",
        "PolynomialEncoder",
        "PolynomialFeatures",
        "PowerTransformer",
        "QuantileEncoder",
        "QuantileTransformer",
        "RankHotEncoder",
        "RobustScaler",
        "Select",
        "SplineTransformer",
        "StandardScaler",
        "SumEncoder",
        "SummaryEncoder",
        "TargetEncoder",
        "Transformer",
        "WOEEncoder",
        "__version__",
        "parquet_to_memmap",
    ]
    assert issubclass(Select, Transformer)
    assert issubclass(EngineError, RuntimeError)
    assert fast_feature_transform.__version__


def test_the_version_is_the_installed_one_and_comes_from_the_extension(tmp_path: Path) -> None:
    assert type(fast_feature_transform.__version__) is str
    assert fast_feature_transform.__version__ == _core.library_version()
    assert fast_feature_transform.__version__ == importlib.metadata.version("fast-feature-transform")
    # REGRESSION: importing the package does not import importlib.metadata. It
    # used to ask the installed metadata for the version, and that import and
    # its search of the installed distributions took about a third of this one
    # with no cached bytecode and about half with the bytecode cached. A child
    # process shows it, because this process has imported the metadata.
    # Where the interpreter's own start imports it, there is nothing to show.
    script: str = (
        "import sys\n"
        "before = 'importlib.metadata' in sys.modules\n"
        "import fast_feature_transform\n"
        "print(before, 'importlib.metadata' in sys.modules)\n"
    )
    command: list[str] = [sys.executable, "-c", script]
    child = subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)  # nosec B603
    assert child.stdout.split() in (["False", "False"], ["True", "True"])


@pytest.mark.parametrize("call", ["pipeline", "transformer", "memmap"])
def test_a_failed_batch_call_removes_the_temporary_directory_it_made(
    call: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # REGRESSION: a call given no output_dir makes a temporary directory, and
    # removes it again when it fails. It used to leave the empty directory.
    temporary: Path = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    numbers: Path = tmp_path / "numbers.parquet"
    pq.write_table(pa.table({"x": [1.0, 2.0, 3.0]}), numbers)
    calls: dict[str, Any] = {
        "pipeline": Pipeline([("select", Select(columns=["x"]))]).fit([numbers]).transform_parquet,
        "transformer": Select(columns=["x"]).fit([numbers]).transform_parquet,
        "memmap": parquet_to_memmap,
    }
    with pytest.raises(EngineError):
        calls[call]([tmp_path / "missing.parquet"])
    assert list(temporary.iterdir()) == []
    with monkeypatch.context() as context:
        context.setattr(tempfile, "mkdtemp", lambda **_: pytest.fail("invalid X created a directory"))
        with pytest.raises(TypeError, match="not a single path"):
            calls[call](str(numbers))
    assert list(temporary.iterdir()) == []

    # A call that succeeds keeps the directory, which holds what it wrote.
    written = calls[call]([numbers])
    (made,) = temporary.iterdir()
    assert made.name.startswith("fast_feature_transform_")
    assert {path.parent for path in ([written] if call == "memmap" else written)} == {made}


def _interrupted_call(made: list[Path], *, wrote: bool, output_dir: Path | None = None) -> None:
    with _output_directory(output_dir) as directory:
        made.append(Path(directory))
        if wrote:
            (made[-1] / "part-00000.parquet").write_bytes(b"rows")
        raise KeyboardInterrupt


def test_an_interrupt_removes_the_temporary_directory_and_any_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An interrupt raised after the engine writes its output still removes
    # the temporary directory. The caller never received its path.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    made: list[Path] = []
    with pytest.raises(KeyboardInterrupt):
        _interrupted_call(made, wrote=False)
    assert not made[0].exists()
    with pytest.raises(KeyboardInterrupt):
        _interrupted_call(made, wrote=True)
    assert not made[1].exists()

    with pytest.raises(KeyboardInterrupt):
        _interrupted_call(made, wrote=True, output_dir=tmp_path)
    assert (tmp_path / "part-00000.parquet").read_bytes() == b"rows"


# Each batch call that makes its own temporary directory runs once with Path
# in its module replaced, so that the call raises the exception the test
# names where it turns the first path the engine returned into a Path: the
# engine has then written all of its output. From the second os.unlink after
# that on, as many os.unlink calls as the test names raise KeyboardInterrupt
# in place of removing their file, as Ctrl-C presses that land in the
# removal do, numbered from 1 in their message. For each call the child
# prints the files the directory held when the call raised, the lines of the
# traceback of the exception that reached the caller that name an exception
# or link two, whether an object in the caller's frame was freed once that
# exception was dropped, with the garbage collector off so that a reference
# cycle keeps it, and what is left in the temporary parent, which it then
# empties. An interrupt that escaped a test would end the whole session, so
# the calls run in a child process.
_INTERRUPTED_CALLS_CHILD: str = """
import gc
import json
import os
import shutil
import sys
import tempfile
import traceback
import weakref
from pathlib import Path

import fast_feature_transform.pipeline
import fast_feature_transform.transformers
from fast_feature_transform import EngineError, Pipeline, Select, parquet_to_memmap

source, parent, first, interrupts = sys.argv[1:]
tempfile.tempdir = parent
first_error = {"KeyboardInterrupt": KeyboardInterrupt, "EngineError": EngineError, "SystemExit": SystemExit}[first]
interrupted_unlinks = range(2, 2 + int(interrupts))
modules = (fast_feature_transform.pipeline, fast_feature_transform.transformers)
real_path, real_unlink = Path, os.unlink
held = []
unlinks = [0]


def output_path(*args):
    path = real_path(*args)
    if path.parent.name.startswith("fast_feature_transform_"):
        held.extend(sorted(os.listdir(path.parent)))
        raise first_error("after the output")
    return path


def unlink(path, *, dir_fd=None):
    if held:
        unlinks[0] += 1
        if unlinks[0] in interrupted_unlinks:
            raise KeyboardInterrupt(f"interrupt {unlinks[0] - 1} in the removal")
    real_unlink(path, dir_fd=dir_fd)


def printed(error):
    text = "".join(traceback.format_exception(error))
    return [line for line in text.splitlines() if line[:1].strip() and not line.startswith("Traceback")]


class Local:
    pass


def caller(call, local):
    in_the_frame = Local()
    local.append(weakref.ref(in_the_frame))
    call()


gc.disable()
pipeline = Pipeline([("select", Select(columns=["x"]))]).fit([source])
selected = Select(columns=["x"]).fit([source])
calls = {
    "Pipeline.transform_parquet": lambda: pipeline.transform_parquet([source]),
    "Pipeline.transform": lambda: pipeline.transform([source]),
    "Pipeline.fit_transform": lambda: Pipeline([("select", Select(columns=["x"]))]).fit_transform([source]),
    "Transformer.transform_parquet": lambda: selected.transform_parquet([source]),
    "Transformer.transform": lambda: selected.transform([source]),
    "parquet_to_memmap": lambda: parquet_to_memmap([source]),
}
results = {}
for name, call in calls.items():
    held.clear()
    unlinks[0] = 0
    raised = None
    local = []
    for module in modules:
        module.Path = output_path
    os.unlink = unlink
    try:
        caller(call, local)
    except (KeyboardInterrupt, EngineError, SystemExit) as error:
        raised = printed(error)
    finally:
        os.unlink = real_unlink
        for module in modules:
            module.Path = real_path
    results[name] = [held[:], raised, local[0]() is None, sorted(os.listdir(parent))]
    for entry in os.listdir(parent):
        shutil.rmtree(os.path.join(parent, entry))
print(json.dumps(results))
"""


def _interrupted_batch_calls(tmp_path: Path, first: str, interrupts: int) -> dict[str, list[Any]]:
    source: Path = tmp_path / "numbers.parquet"
    pq.write_table(pa.table({"x": [1.0, 2.0, 3.0]}), source, row_group_size=1)
    parent: Path = tmp_path / "temporary"
    parent.mkdir()
    arguments: list[str] = [str(source), str(parent), first, str(interrupts)]
    command: list[str] = [sys.executable, "-c", _INTERRUPTED_CALLS_CHILD, *arguments]
    child = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=60, check=False)  # nosec B603
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


# What each call's directory held when the call raised.
_PARTS: list[str] = ["part-00000.parquet", "part-00001.parquet", "part-00002.parquet"]
_HELD: dict[str, list[str]] = {
    "Pipeline.transform_parquet": _PARTS,
    "Pipeline.transform": _PARTS,
    "Pipeline.fit_transform": _PARTS,
    "Transformer.transform_parquet": _PARTS,
    "Transformer.transform": _PARTS,
    "parquet_to_memmap": ["data.mmap", "index.json"],
}


def _removed_after_the_output(raised: list[str]) -> dict[str, list[Any]]:
    # For each call: what its directory held when the call raised, the
    # traceback lines the test names, the caller's frame freed without the
    # garbage collector, and the empty temporary parent.
    return {name: [held, raised, True, []] for name, held in _HELD.items()}


def test_an_interrupt_after_a_batch_call_wrote_its_output_removes_the_directory_with_the_output(
    tmp_path: Path,
) -> None:
    # A batch call given no output_dir removes the temporary directory it
    # made, with all the output the engine wrote, when an interrupt keeps it
    # from returning the paths: the caller never learns where they are. A
    # call that removed only an empty directory would leave every file here.
    raised: list[str] = ["KeyboardInterrupt: after the output"]
    assert _interrupted_batch_calls(tmp_path, "KeyboardInterrupt", 0) == _removed_after_the_output(raised)


@pytest.mark.parametrize(
    ("first", "raised"),
    [
        ("KeyboardInterrupt", ["KeyboardInterrupt: after the output"]),
        (
            "EngineError",
            [
                "fast_feature_transform._core.EngineError: after the output",
                "During handling of the above exception, another exception occurred:",
                "KeyboardInterrupt: interrupt 1 in the removal",
            ],
        ),
        (
            "SystemExit",
            [
                "SystemExit: after the output",
                "During handling of the above exception, another exception occurred:",
                "KeyboardInterrupt: interrupt 1 in the removal",
            ],
        ),
    ],
    ids=["KeyboardInterrupt", "EngineError", "SystemExit"],
)
def test_interrupts_that_land_in_the_removal_start_it_over_and_the_call_raises_an_interrupt(
    first: str, raised: list[str], tmp_path: Path
) -> None:
    # REGRESSION: a KeyboardInterrupt that lands in the removal of the
    # temporary directory starts the removal over, however often one lands.
    # The call then raises the interrupt that made it remove the directory,
    # or, when an exception that is not an interrupt made it, the first
    # interrupt that landed, with that exception as its context, so that
    # code that catches the exception does not lose a Ctrl-C. That holds for
    # an EngineError and for a SystemExit, which is not an Exception. The
    # exception that reaches the caller does not keep the caller's frames
    # alive once the caller drops it. A second Ctrl-C during the removal used
    # to stop it with the rest of the output left. Ten interrupts in a row
    # need eleven attempts, so a removal that gives up after ten attempts or
    # fewer leaves files here.
    assert _interrupted_batch_calls(tmp_path, first, 10) == _removed_after_the_output(raised)


# Pipeline.transform_parquet raises the exception the test names where Path
# in the pipeline module turns the first part's path into a Path, after the
# engine wrote its three parts, and the second os.unlink of the removal
# raises KeyboardInterrupt, so the removal starts over. An INSTRUCTION
# callback of sys.monitoring marks a SIGINT pending right before the
# helper's backward jump to the next attempt, without a check for it:
# interrupt_main runs inside a for loop's own iteration, where the
# interpreter does not check for a signal. The jump checks, so a second
# interrupt lands there. With the garbage collector off, the child prints
# the traceback lines of the exception that reached the caller that name an
# exception or link two, whether the interrupt was set at the jump, and
# whether an object in the caller's frame was freed once that exception was
# dropped.
_INTERRUPT_BETWEEN_ATTEMPTS_CHILD: str = """
import _thread
import dis
import gc
import json
import os
import signal
import sys
import tempfile
import traceback
import weakref
from pathlib import Path

import fast_feature_transform.pipeline
from fast_feature_transform import EngineError, Pipeline, Select
from fast_feature_transform.transformers import _output_directory

source, parent, first = sys.argv[1:]
tempfile.tempdir = parent
signal.signal(signal.SIGINT, signal.default_int_handler)
first_error = {"KeyboardInterrupt": KeyboardInterrupt, "EngineError": EngineError}[first]
code = _output_directory.__wrapped__.__code__
(jump,) = [instruction.offset for instruction in dis.get_instructions(code) if instruction.opname == "JUMP_BACKWARD"]
monitoring = sys.monitoring
tool = monitoring.DEBUGGER_ID
monitoring.use_tool_id(tool, "interrupts")
real_path, real_unlink = Path, os.unlink
unlinks = [0]
reached = []


def output_path(*args):
    path = real_path(*args)
    if path.parent.name.startswith("fast_feature_transform_"):
        raise first_error("after the output")
    return path


def unlink(path, *, dir_fd=None):
    unlinks[0] += 1
    if unlinks[0] == 2:
        raise KeyboardInterrupt("interrupt 1 in the removal")
    real_unlink(path, dir_fd=dir_fd)


def before(executing, offset):
    if offset == jump:
        reached.append(offset)
        monitoring.set_local_events(tool, code, 0)
        for _ in iter(_thread.interrupt_main, None):
            pass


class Local:
    pass


def caller(local):
    in_the_frame = Local()
    local.append(weakref.ref(in_the_frame))
    pipeline.transform_parquet([source])


gc.disable()
pipeline = Pipeline([("select", Select(columns=["x"]))]).fit([source])
local = []
raised = None
fast_feature_transform.pipeline.Path = output_path
os.unlink = unlink
monitoring.register_callback(tool, monitoring.events.INSTRUCTION, before)
monitoring.set_local_events(tool, code, monitoring.events.INSTRUCTION)
try:
    caller(local)
except (KeyboardInterrupt, EngineError) as error:
    text = "".join(traceback.format_exception(error))
    raised = [line for line in text.splitlines() if line[:1].strip() and not line.startswith("Traceback")]
finally:
    monitoring.set_local_events(tool, code, 0)
    os.unlink = real_unlink
    fast_feature_transform.pipeline.Path = real_path
print(json.dumps([raised, reached == [jump], local[0]() is None]))
"""


@pytest.mark.parametrize("first", ["KeyboardInterrupt", "EngineError"])
def test_an_interrupt_at_the_jump_between_two_attempts_of_the_removal_leaves_the_callers_frames_free(
    tmp_path: Path, first: str
) -> None:
    # REGRESSION: the removal deletes the first interrupt that landed in it
    # on every way out, so the exception that reaches the caller holds no
    # reference cycle, and the caller's frames are freed as soon as the
    # caller drops it. An interrupt at the jump between two attempts stops
    # the removal and reaches the caller, and the first interrupt, whose
    # traceback holds the helper's frame, used to stay in that frame until
    # the garbage collector ran.
    source: Path = tmp_path / "numbers.parquet"
    pq.write_table(pa.table({"x": [1.0, 2.0, 3.0]}), source, row_group_size=1)
    parent: Path = tmp_path / "temporary"
    parent.mkdir()
    command: list[str] = [sys.executable, "-c", _INTERRUPT_BETWEEN_ATTEMPTS_CHILD, str(source), str(parent), first]
    child = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=60, check=False)  # nosec B603
    assert child.returncode == 0, child.stderr
    call: str = "KeyboardInterrupt" if first == "KeyboardInterrupt" else "fast_feature_transform._core.EngineError"
    raised: list[str] = [
        f"{call}: after the output",
        "During handling of the above exception, another exception occurred:",
        "KeyboardInterrupt",
    ]
    assert json.loads(child.stdout) == [raised, True, True]


# The pipeline writes one part per row group of a file of 512 rows in 512 row
# groups, and the call raises KeyboardInterrupt where Path in its module
# turns the first part's path into a Path. A watcher thread then sends a real
# SIGINT as soon as the directory loses a file, which is the removal running,
# and a wrapper around shutil.rmtree records an interrupt that passes through
# it. On a loaded machine the signal can land after the removal, so the child
# makes up to three attempts and stops at the first whose signal landed in
# the removal or that left something. For each attempt it prints whether the
# signal landed in the removal, the message of the exception that reached the
# caller, and the number of files in each directory left in the temporary
# parent.
_SECOND_INTERRUPT_CHILD: str = """
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import fast_feature_transform.pipeline
from fast_feature_transform import Pipeline, Select

source, parent = sys.argv[1:]
tempfile.tempdir = parent
# Python leaves SIGINT ignored in a process that starts with it ignored, as
# a background job of a shell script does; this installs the handler that
# Python installs otherwise.
signal.signal(signal.SIGINT, signal.default_int_handler)
# The standard build passes the GIL from thread to thread every 0.1 ms here
# rather than every 5 ms, so the watcher sees the removal start in time.
sys.setswitchinterval(0.0001)
real_path, real_rmtree = Path, shutil.rmtree
pipeline = Pipeline([("select", Select(columns=["x"]))]).fit([source], threads=1)


def attempt():
    written = []
    landed = []
    raised_first = threading.Event()
    done = threading.Event()

    def output_path(*args):
        path = real_path(*args)
        written.extend([path.parent, len(os.listdir(path.parent))])
        raised_first.set()
        raise KeyboardInterrupt("first")

    def rmtree(*args, **kwargs):
        try:
            real_rmtree(*args, **kwargs)
        except KeyboardInterrupt:
            landed.append(True)
            raise

    def watch():
        raised_first.wait()
        while written and not done.is_set():
            try:
                if len(os.listdir(written[0])) < written[1]:
                    os.kill(os.getpid(), signal.SIGINT)
                    return
            except FileNotFoundError:
                return

    watcher = threading.Thread(target=watch)
    watcher.start()
    raised = None
    try:
        fast_feature_transform.pipeline.Path = output_path
        shutil.rmtree = rmtree
        try:
            pipeline.transform_parquet([source])
        except KeyboardInterrupt as error:
            raised = str(error)
        finally:
            shutil.rmtree = real_rmtree
            fast_feature_transform.pipeline.Path = real_path
        done.set()
        raised_first.set()
        watcher.join()
        # A signal sent just before the call raised lands here at the latest.
        time.sleep(0.05)
    except KeyboardInterrupt:
        done.set()
        raised_first.set()
        watcher.join()
    left = {name: len(os.listdir(os.path.join(parent, name))) for name in os.listdir(parent)}
    return {"landed": bool(landed), "raised": raised, "left": left}


attempts = [attempt()]
while len(attempts) < 3 and not attempts[-1]["landed"] and not attempts[-1]["left"]:
    attempts.append(attempt())
print(json.dumps(attempts))
"""


def test_a_second_ctrl_c_during_the_removal_of_the_temporary_directory_leaves_nothing(tmp_path: Path) -> None:
    # REGRESSION: a SIGINT that lands while a batch call removes its
    # temporary directory starts the removal over, and the call raises the
    # first interrupt once the directory is gone. It used to stop the
    # removal with most of the 512 parts left.
    source: Path = tmp_path / "rows.parquet"
    pq.write_table(pa.table({"x": [float(row) for row in range(512)]}), source, row_group_size=1)
    parent: Path = tmp_path / "temporary"
    parent.mkdir()
    command: list[str] = [sys.executable, "-c", _SECOND_INTERRUPT_CHILD, str(source), str(parent)]
    child = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=120, check=False)  # nosec B603
    assert child.returncode == 0, child.stderr
    attempts: list[dict[str, Any]] = json.loads(child.stdout)
    # Nothing is left, whether the signal landed in the removal or after it.
    assert [attempt["left"] for attempt in attempts] == [{}] * len(attempts)
    if not attempts[-1]["landed"]:
        # A loaded machine can deliver the signal after the removal in all
        # three attempts. That shows nothing about the removal.
        pytest.skip("the second interrupt landed outside the removal in all three attempts")
    assert attempts[-1]["raised"] == "first"


class _PathLike:
    """An os.PathLike that is not a pathlib.Path, so str() of it is not its path."""

    def __init__(self, path: str | bytes) -> None:
        """Hold the path.

        Args:
            path: What __fspath__ gives.

        """
        self.path: str | bytes = path

    def __fspath__(self) -> str | bytes:
        """Give the path.

        Returns:
            The path given at construction.

        """
        return self.path


class _Elsewhere(str):
    """A str whose __str__ names a directory other than the one its text names."""

    @override
    def __str__(self) -> str:
        """Name another directory.

        Returns:
            'elsewhere'.

        """
        return "elsewhere"


# Every public call that takes a directory. None is refused only where the
# call needs a directory; elsewhere it means a temporary directory, or the
# system's temporary directory for temp_dir.
_PATH_CALLS: list[str] = [
    "Pipeline.transform_parquet",
    "Pipeline.transform",
    "Pipeline.fit_transform",
    "Pipeline.transform_memmap",
    "Transformer.transform_parquet",
    "Transformer.transform",
    "Transformer.transform_memmap",
    "parquet_to_memmap",
    "Pipeline.save",
    "Pipeline.load",
    "Pipeline.fit temp_dir",
    "Pipeline.fit_transform temp_dir",
    "Transformer.fit temp_dir",
]


def _path_call(
    call: str, source: Path, unfitted: Pipeline, standalone: Select
) -> tuple[str, bool, Callable[[Any], Any]]:
    """Make one of _PATH_CALLS.

    Args:
        call: The name in _PATH_CALLS.
        source: A Parquet file with the f64 column x.
        unfitted: A pipeline that only the fit calls fit.
        standalone: A transformer that only the fit calls fit.

    Returns:
        The argument's name, whether None is refused, and a function that
        makes the call with a value for the argument.

    """
    fitted: Pipeline = Pipeline([("select", Select(columns=["x"]))]).fit([source])
    selected: Select = Select(columns=["x"]).fit([source])
    calls: dict[str, tuple[str, bool, Callable[[Any], Any]]] = {
        "Pipeline.transform_parquet": ("output_dir", False, lambda v: fitted.transform_parquet([source], output_dir=v)),
        "Pipeline.transform": ("output_dir", False, lambda v: fitted.transform([source], output_dir=v)),
        "Pipeline.fit_transform": ("output_dir", False, lambda v: unfitted.fit_transform([source], output_dir=v)),
        "Pipeline.transform_memmap": ("output_dir", True, lambda v: fitted.transform_memmap([source], output_dir=v)),
        "Transformer.transform_parquet": (
            "output_dir",
            False,
            lambda v: selected.transform_parquet([source], output_dir=v),
        ),
        "Transformer.transform": ("output_dir", False, lambda v: selected.transform([source], output_dir=v)),
        "Transformer.transform_memmap": (
            "output_dir",
            True,
            lambda v: selected.transform_memmap([source], output_dir=v),
        ),
        "parquet_to_memmap": ("output_dir", False, lambda v: parquet_to_memmap([source], output_dir=v)),
        "Pipeline.save": ("path", True, fitted.save),
        "Pipeline.load": ("path", True, Pipeline.load),
        "Pipeline.fit temp_dir": ("temp_dir", False, lambda v: unfitted.fit([source], temp_dir=v)),
        "Pipeline.fit_transform temp_dir": ("temp_dir", False, lambda v: unfitted.fit_transform([source], temp_dir=v)),
        "Transformer.fit temp_dir": ("temp_dir", False, lambda v: standalone.fit([source], temp_dir=v)),
    }
    return calls[call]


def _listing(*roots: Path) -> list[str]:
    return sorted(str(path) for root in roots for path in root.rglob("*"))


@pytest.mark.parametrize("method", ["fit", "transform", "transform_dict", "transform_parquet", "transform_memmap"])
def test_shared_methods_describe_the_same_public_contract(method: str) -> None:
    assert getattr(Pipeline, method).__doc__ == getattr(Transformer, method).__doc__


@pytest.mark.parametrize("path", [_PathLike(b"file"), "file\ud800"])
def test_a_source_path_must_give_utf8_text(path: Any) -> None:
    error = TypeError if isinstance(path, _PathLike) else ValueError
    with pytest.raises(error, match="^X must be a "):
        parquet_to_memmap([path])


@pytest.mark.parametrize("call", _PATH_CALLS)
def test_a_path_that_names_no_directory_is_refused_before_anything_is_written(
    call: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # REGRESSION: None where a directory is needed, bytes, an empty string and
    # a NUL are refused before anything is written. An output_dir and the path
    # of save and load used to go through str(): None wrote into ./None and
    # bytes into ./b'tgt'. With a NUL, a batch call created the directory that
    # the text before it names and then failed, and save removed that
    # directory when it was empty. load('') read /manifest.json.
    source: Path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": [1.0, 2.0, 3.0]}), source)
    temporary: Path = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    work: Path = tmp_path / "work"
    (work / "kept").mkdir(parents=True)
    monkeypatch.chdir(work)
    unfitted: Pipeline = Pipeline([("select", Select(columns=["x"]))])
    standalone: Select = Select(columns=["x"])
    what, needs_directory, run = _path_call(call, source, unfitted, standalone)

    class _SneakyPath(str):
        def __bool__(self) -> bool:
            return True

        def __contains__(self, item: object) -> bool:
            return False

    refused: list[tuple[Any, type[Exception], str]] = [
        (7, TypeError, "must be a str or os.PathLike, got int"),
        (b"tgt", TypeError, "must be a str path, got bytes; decode it with os.fsdecode"),
        (_PathLike(b"tgt"), TypeError, "must be a str path, got bytes; decode it with os.fsdecode"),
        ("bad\ud800", ValueError, "must be a UTF-8 path, got 'bad\\ud800'"),
        ("new\0junk", ValueError, "must not hold a NUL character, got 'new\\x00junk'"),
        ("kept\0junk", ValueError, "must not hold a NUL character, got 'kept\\x00junk'"),
        (_SneakyPath("new\0junk"), ValueError, "must not hold a NUL character, got 'new\\x00junk'"),
        (_PathLike(_SneakyPath("new\0junk")), ValueError, "must not hold a NUL character, got 'new\\x00junk'"),
    ]
    if what != "temp_dir":
        # An empty temp_dir means the system temporary directory, as None does.
        refused.append(("", ValueError, "must not be empty; pass '.' for the current directory"))
        refused.append((_SneakyPath(""), ValueError, "must not be empty; pass '.' for the current directory"))
    if needs_directory:
        refused.append((None, TypeError, "must be a str or os.PathLike, got NoneType"))
    before: list[str] = _listing(work, temporary)
    assert before == [str(work / "kept")]
    for value, error, message in refused:
        with pytest.raises(error, match=f"^{re.escape(f'{what} {message}')}$"):
            run(value)
        assert _listing(work, temporary) == before, value
    # A refused directory is refused before a fit starts.
    assert unfitted._binding == (None, "", None)
    assert standalone._binding is None


@pytest.mark.parametrize("call", _PATH_CALLS)
def test_a_path_is_read_through_os_fspath(call: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # REGRESSION: an output_dir and the path of save and load are read through
    # os.fspath, as temp_dir and X are. str() of an os.PathLike other than
    # pathlib.Path is not its path: these calls used to write into a new
    # directory named after its repr, ./<_PathLike object at 0x...>, and
    # return, and load refused the path.
    source: Path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": [1.0, 2.0, 3.0]}), source)
    temporary: Path = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    work: Path = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    unfitted: Pipeline = Pipeline([("select", Select(columns=["x"]))])
    what, _, run = _path_call(call, source, unfitted, Select(columns=["x"]))
    written: dict[str, list[str]] = {
        "output_dir": ["data.mmap", "index.json"] if "memmap" in call else ["part-00000.parquet"],
        "path": ["manifest.json"],
        "temp_dir": [],
    }
    expected: list[str] = written[what]
    # A str subclass names the directory its text holds: its __str__, which
    # names another one, is not called.
    for kind in ("str", "str subclass", "Path", "PathLike", "DirEntry"):
        shutil.rmtree(work / "tgt", ignore_errors=True)
        (work / "tgt").mkdir()
        if call == "Pipeline.load":
            Pipeline([("select", Select(columns=["x"]))]).fit([source]).save("tgt")
        with os.scandir(".") as entries:
            entry: os.DirEntry[str] = next(entry for entry in entries if entry.name == "tgt")
        value: Any = {
            "str": "tgt",
            "str subclass": _Elsewhere("tgt"),
            "Path": Path("tgt"),
            "PathLike": _PathLike("tgt"),
            "DirEntry": entry,
        }[kind]
        result: Any = run(value)
        assert sorted(path.name for path in work.iterdir()) == ["tgt"], kind
        assert sorted(path.name for path in (work / "tgt").iterdir()) == expected, kind
        if call == "Pipeline.load":
            assert result.transform_dict({"x": 2.0}) == {"x": 2.0}, kind
        elif what == "output_dir":
            paths: list[Any] = result if isinstance(result, list) else [result]
            assert {Path(path).resolve().parent for path in paths} == {(work / "tgt").resolve()}, kind


def test_nested_pipeline_refuses_to_transform_on_its_own(train_files: list[str]) -> None:
    outer: Pipeline = _nested().fit(train_files)
    features = outer["features"]
    assert isinstance(features, Pipeline)
    with pytest.raises(RuntimeError, match="'features' is a step of a larger pipeline; call this on the root pipeline"):
        features.transform_dict({"device": "mob", "source": "a", "price": 1.0})
    with pytest.raises(RuntimeError, match="call this on the root pipeline"):
        features.transform_parquet(train_files)
    assert outer.transform_dict({"device": "mob", "source": "a", "price": 1.0}) == {"device": MOB_INDEX, "source": 1}


def test_an_unpickled_nested_pipeline_refuses_to_run_on_its_own_without_loading_its_manifest(
    train_files: list[str],
) -> None:
    # A nested pipeline pickled on its own restores as a view over the whole
    # saved pipeline, and it is refused without loading that manifest.
    features = _nested().fit(train_files)["features"]
    assert isinstance(features, Pipeline)
    restored: Pipeline = pickle.loads(pickle.dumps(features))
    with pytest.raises(RuntimeError, match=r"^Pipeline 'features' is a step of a larger pipeline"):
        restored.stages_json()
    with pytest.raises(RuntimeError, match=r"^Pipeline 'features' is a step of a larger pipeline"):
        restored.transform_dict({"device": "mob", "source": "a"})
    assert restored._binding[0] is None


def test_stages_json_lists_every_step_in_execution_order(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    assert json.loads(pipeline.stages_json()) == [
        {"stage": "features.select", "kernel": "select", "params": {"columns": ["device", "source"]}},
        {"stage": "encode", "kernel": "label_encode", "params": {"columns": ["device", "source"], "min_count": 1}},
    ]


def test_stages_state_maps_every_stage_to_what_it_learned_in_order(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    states: dict[str, Any] = json.loads(pipeline.stages_state())
    assert list(states) == ["features.select", "encode"]
    assert states["features.select"] == {}
    encoder = pipeline["encode"]
    assert isinstance(encoder, LabelEncoder)
    assert states["encode"]["label_maps"] == encoder.label_maps_
    assert states["encode"]["label_maps"]["device"] == {"desk": 1, "mob": MOB_INDEX, "tab": 3}
    # Each value is exactly the state the artifact stores for that stage.
    manifest: dict[str, Any] = json.loads(pipeline._require_handle().manifest_json())
    assert states == {op["stage"]: op["state"] for op in manifest["ops"]}


def test_stages_json_and_stages_state_survive_save_load_and_pickle(train_files: list[str], tmp_path: Path) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    pipeline.save(tmp_path / "artifact")
    loaded: Pipeline = Pipeline.load(tmp_path / "artifact")
    assert loaded.stages_json() == pipeline.stages_json()
    assert loaded.stages_state() == pipeline.stages_state()
    # Each method is the first call on its own unpickled copy, since an
    # unpickled pipeline loads its artifact on first use.
    payload: bytes = pickle.dumps(pipeline)
    for method in ("stages_json", "stages_state"):
        restored: Pipeline = pickle.loads(payload)
        assert restored._binding[0] is None
        assert getattr(restored, method)() == getattr(pipeline, method)()


def test_stages_json_and_stages_state_refuse_unfitted_and_nested_pipelines(train_files: list[str]) -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        _nested().stages_json()
    with pytest.raises(RuntimeError, match="not fitted"):
        _nested().stages_state()
    features = _nested().fit(train_files)["features"]
    assert isinstance(features, Pipeline)
    with pytest.raises(RuntimeError, match="call this on the root pipeline"):
        features.stages_json()
    with pytest.raises(RuntimeError, match="call this on the root pipeline"):
        features.stages_state()


def test_transform_parquet_rejects_a_bare_path_and_non_paths(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    encoder: LabelEncoder = LabelEncoder(columns=["device"]).fit(train_files)
    bare_path: Any = Path(train_files[0])
    records: Any = [{"device": "mob"}]
    for target in (pipeline, encoder):
        with pytest.raises(TypeError, match="wrap it in a list"):
            target.transform_parquet(bare_path)
        with pytest.raises(TypeError, match="element"):
            target.transform_parquet(records)
    with pytest.raises(TypeError, match="wrap it in a list"):
        pipeline.fit(bare_path)


def test_constructor_arguments_are_validated() -> None:
    bare_string: Any = "device"
    numbers: Any = [1, 2]
    text_count: Any = "2"
    a_class: Any = Select
    not_a_pair: Any = [Select(columns=["a"])]
    with pytest.raises(TypeError, match="not a single string"):
        Select(columns=bare_string)
    with pytest.raises(ValueError, match="at least one column"):
        Select(columns=[])
    with pytest.raises(TypeError, match="list of column names"):
        LabelEncoder(columns=numbers)
    with pytest.raises(TypeError, match="min_count must be an integer"):
        LabelEncoder(min_count=text_count)
    with pytest.raises(ValueError, match="min_count must be >= 1"):
        LabelEncoder(min_count=0)
    # REGRESSION: the kernels read an integer argument as an int64, and 2**63
    # used to reach them, where it was read wrapped or refused only at fit.
    with pytest.raises(ValueError, match=r"LabelEncoder: min_count must be an integer from -2\*\*63 to 2\*\*63 - 1"):
        LabelEncoder(min_count=2**63)
    with pytest.raises(TypeError, match="must be a Transformer or Pipeline instance"):
        Pipeline([("s", a_class)])
    with pytest.raises(TypeError, match="pair"):
        Pipeline(not_a_pair)


# Options that take a string from a fixed set: at least one of every
# constructor that checks one with _one_of, both of the target encoders', and
# the two checked with messages of their own.
_STRING_OPTIONS: list[tuple[type[Transformer], dict[str, Any], str]] = [
    (OrdinalEncoder, {"handle_unknown": "return_nan"}, "handle_unknown"),
    (OrdinalEncoder, {"handle_missing": "error"}, "handle_missing"),
    (OneHotEncoder, {"handle_unknown": "indicator"}, "handle_unknown"),
    (BinaryEncoder, {"handle_missing": "return_nan"}, "handle_missing"),
    (HelmertEncoder, {"handle_unknown": "error"}, "handle_unknown"),
    (CountEncoder, {"handle_unknown": "return_nan"}, "handle_unknown"),
    (CountEncoder, {"handle_missing": "error"}, "handle_missing"),
    (TargetEncoder, {"target": "y", "handle_unknown": "error"}, "handle_unknown"),
    (WOEEncoder, {"target": "y", "handle_missing": "return_nan"}, "handle_missing"),
    (CatBoostEncoder, {"target": "y", "handle_unknown": "error"}, "handle_unknown"),
    (JamesSteinEncoder, {"target": "y", "handle_missing": "return_nan"}, "handle_missing"),
    (JamesSteinEncoder, {"target": "y", "model": "pooled"}, "model"),
    (QuantileEncoder, {"target": "y", "handle_unknown": "return_nan"}, "handle_unknown"),
    (SummaryEncoder, {"target": "y", "handle_missing": "error"}, "handle_missing"),
    (Normalizer, {"columns": ["x"], "norm": "l1"}, "norm"),
    (QuantileTransformer, {"output_distribution": "normal"}, "output_distribution"),
    (KBinsDiscretizer, {"encode": "ordinal"}, "encode"),
    (KBinsDiscretizer, {"strategy": "uniform"}, "strategy"),
    (SplineTransformer, {"columns": ["x"], "extrapolation": "linear"}, "extrapolation"),
    (PowerTransformer, {"columns": ["x"], "method": "box-cox"}, "method"),
    (HashingEncoder, {"columns": ["c"], "hash_method": "md5"}, "hash_method"),
    (CountEncoder, {"combine_min_nan_groups": "force"}, "combine_min_nan_groups"),
]


@pytest.mark.parametrize(
    ("transformer", "arguments", "option"),
    _STRING_OPTIONS,
    ids=[f"{transformer.__name__}-{option}" for transformer, _, option in _STRING_OPTIONS],
)
def test_an_option_given_as_an_enum_of_strings_is_taken_as_its_value(
    transformer: type[Transformer], arguments: dict[str, Any], option: str
) -> None:
    # REGRESSION: an option given as a str subclass is stored as the plain
    # string it equals. An Enum with a str mixin equals its value and prints
    # as "Member.NAME": the encoders that printed it were refused at fit, and
    # those that kept the member itself were not.
    member: Any = enum.Enum("Member", {"NAME": arguments[option]}, type=str).NAME
    plain: Transformer = transformer(**arguments)
    given: Transformer = transformer(**{**arguments, option: member})
    assert type(getattr(given, option)) is str
    assert getattr(given, option) == arguments[option]
    assert given.params() == plain.params()
    assert json.dumps(given.params()) == json.dumps(plain.params())


class _UnhashableText(str):
    """A str that cannot be hashed."""

    __slots__ = ()
    __hash__ = None


class _ArrayEquality:
    """A value that hashes as a string does and compares as an array of two elements, which has no truth value."""

    def __init__(self, text: str) -> None:
        """Take the string whose hash this value shares.

        Args:
            text: The string.

        """
        self.text: str = text

    def __hash__(self) -> int:
        """Hash as the string does.

        Returns:
            The string's hash.

        """
        return hash(self.text)

    def __eq__(self, other: object) -> Any:
        """Compare as numpy compares an array of two elements.

        Args:
            other: The object compared with.

        Returns:
            An array of two elements.

        """
        return np.array([True, False])


@pytest.mark.parametrize(
    ("transformer", "arguments", "option"),
    _STRING_OPTIONS,
    ids=[f"{transformer.__name__}-{option}" for transformer, _, option in _STRING_OPTIONS],
)
def test_an_option_given_a_value_it_cannot_hash_or_compare_raises_its_own_error(
    transformer: type[Transformer], arguments: dict[str, Any], option: str
) -> None:
    # REGRESSION: an option reads a str by its text, and refuses any other
    # value with its own ValueError, which names the option. A value that
    # cannot be hashed, or whose comparison with a string has no truth value,
    # used to raise the TypeError of hashing it or numpy's ValueError about
    # an array's truth value, neither of which names the option.
    accepted: str = arguments[option]
    for value in ([accepted], np.array([accepted, accepted]), _ArrayEquality(accepted)):
        with pytest.raises(ValueError, match=f"^{transformer.__name__}: {option} must be "):
            transformer(**{**arguments, option: value})
    given: Transformer = transformer(**{**arguments, option: _UnhashableText(accepted)})
    assert type(getattr(given, option)) is str
    assert getattr(given, option) == accepted


def test_type_tags_and_aggregates_given_as_an_enum_of_strings_are_taken_as_their_values() -> None:
    tag: Any = enum.Enum("Tag", {"NAME": "f64"}, type=str).NAME
    aggregate: Any = enum.Enum("Aggregate", {"NAME": "mean"}, type=str).NAME
    cast: Cast = Cast({"x": tag})
    assert [type(value) for value in cast.types.values()] == [str]
    assert cast.params() == Cast({"x": "f64"}).params()
    group: GroupAgg = GroupAgg(key="k", aggs={"x": [aggregate]})
    assert [type(value) for value in group.aggs["x"]] == [str]
    assert group.params() == GroupAgg(key="k", aggs={"x": ["mean"]}).params()


def test_type_tags_and_aggregates_that_cannot_be_hashed_are_read_by_their_text() -> None:
    # REGRESSION: a type tag or an aggregate is read by its text, as every
    # string option is. One that could not be hashed used to raise the bare
    # TypeError of hashing it.
    cast: Cast = Cast({"x": _UnhashableText("f64")})
    assert [type(value) for value in cast.types.values()] == [str]
    assert cast.params() == Cast({"x": "f64"}).params()
    group: GroupAgg = GroupAgg(key="k", aggs={"x": [_UnhashableText("mean"), "max"]})
    assert [type(value) for value in group.aggs["x"]] == [str, str]
    assert group.params() == GroupAgg(key="k", aggs={"x": ["mean", "max"]}).params()
    with pytest.raises(ValueError, match="GroupAgg: column 'x' lists an aggregate more than once"):
        GroupAgg(key="k", aggs={"x": [_UnhashableText("mean"), "mean"]})


def test_an_encoder_whose_option_is_an_enum_fits_like_one_given_the_string(tmp_path: Path) -> None:
    source: Path = tmp_path / "train.parquet"
    pq.write_table(pa.table({"c": ["a", "b", "a", "b"], "y": [0.0, 1.0, 1.0, 0.0]}), source)
    member: Any = enum.Enum("Member", {"NAME": "return_nan"}, type=str).NAME
    pairs: list[tuple[Transformer, Transformer]] = [
        (
            OrdinalEncoder(columns=["c"], handle_unknown=member),
            OrdinalEncoder(columns=["c"], handle_unknown="return_nan"),
        ),
        (
            QuantileEncoder(target="y", columns=["c"], handle_unknown=member),
            QuantileEncoder(target="y", columns=["c"], handle_unknown="return_nan"),
        ),
    ]
    for given, plain in pairs:
        given.fit([source])
        plain.fit([source])
        for record in ({"c": "a", "y": 0.0}, {"c": "never seen", "y": 0.0}):
            assert repr(given.transform_dict(dict(record))) == repr(plain.transform_dict(dict(record)))


# Where an option holds the value a test varies: alone, or as one member of
# the pair or list the option takes.
_PLACES: dict[str, Callable[[Any], Any]] = {
    "v": lambda value: value,
    "(1, v)": lambda value: (1, value),
    "[v]": lambda value: [value],
    "(v, 9)": lambda value: (value, 9),
    "(v, 90)": lambda value: (value, 90),
}

# Every number option of every transformer: the arguments the transformer
# needs besides it, where the value goes, what the option takes ("integer",
# "number", or "count or share", where an integer is a count and any other
# number a share), and a whole number it accepts.
_NUMBER_OPTIONS: list[tuple[type[Transformer], dict[str, Any], str, str, str, int]] = [
    (LabelEncoder, {}, "min_count", "v", "integer", 2),
    (OrdinalEncoder, {}, "index_start", "v", "integer", 2),
    (BaseNEncoder, {}, "base", "v", "integer", 2),
    (HashingEncoder, {"columns": ["c"]}, "n_components", "v", "integer", 2),
    (TargetEncoder, {"target": "y"}, "min_samples_leaf", "v", "integer", 2),
    (QuantileTransformer, {}, "n_quantiles", "v", "integer", 2),
    (KBinsDiscretizer, {}, "n_bins", "v", "integer", 2),
    (PolynomialFeatures, {"columns": ["x"]}, "degree", "v", "integer", 2),
    (PolynomialFeatures, {"columns": ["x"]}, "degree", "(1, v)", "integer", 2),
    (SplineTransformer, {"columns": ["x"]}, "n_knots", "v", "integer", 5),
    (SplineTransformer, {"columns": ["x"]}, "degree", "v", "integer", 2),
    (CountEncoder, {}, "handle_unknown", "v", "integer", 2),
    (CountEncoder, {}, "min_group_size", "v", "count or share", 2),
    (TargetEncoder, {"target": "y"}, "smoothing", "v", "number", 2),
    (WOEEncoder, {"target": "y"}, "regularization", "v", "number", 2),
    (MEstimateEncoder, {"target": "y"}, "m", "v", "number", 2),
    (CatBoostEncoder, {"target": "y"}, "a", "v", "number", 2),
    (QuantileEncoder, {"target": "y"}, "quantile", "v", "number", 1),
    (QuantileEncoder, {"target": "y"}, "m", "v", "number", 2),
    (SummaryEncoder, {"target": "y"}, "quantiles", "[v]", "number", 1),
    (SummaryEncoder, {"target": "y"}, "m", "v", "number", 2),
    (MinMaxScaler, {}, "feature_range", "(v, 9)", "number", 2),
    (Binarizer, {"columns": ["x"]}, "threshold", "v", "number", 2),
    (RobustScaler, {}, "quantile_range", "(v, 90)", "number", 20),
]
_NUMBER_OPTION_IDS: list[str] = [
    f"{transformer.__name__}-{option}-{place}" for transformer, _, option, place, _, _ in _NUMBER_OPTIONS
]

# Each makes, from a whole number, an integer of one kind: an int, every
# numpy integer type, an IntEnum member, and a numpy integer array of no
# dimensions, which operator.index reads as an int.
_INTEGER_KINDS: list[Callable[[int], Any]] = [
    int,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    lambda whole: enum.IntEnum("Whole", {"N": whole}).N,
    np.array,
]
# Each makes, from a whole number, a number that is not an integer.
_FLOAT_KINDS: list[Callable[[int], Any]] = [float, np.float16, np.float32, np.float64, fractions.Fraction]
# Each makes, from a whole number, a value that is not a number. numpy
# registers timedelta64 as a numbers.Integral, and float() reads one in
# nanoseconds as its count and refuses one in seconds.
_NOT_NUMBERS: list[Callable[[int], Any]] = [
    lambda whole: whole > 0,
    lambda whole: np.bool_(whole > 0),
    decimal.Decimal,
    str,
    complex,
    lambda whole: np.array(float(whole)),
    lambda whole: np.timedelta64(whole, "ns"),
    lambda whole: np.timedelta64(whole, "s"),
]


def _types(value: Any) -> Any:
    """Name the type of a value and, inside dicts, lists and tuples, of every member.

    Args:
        value: The value to describe.

    Returns:
        The type names, nested as the value is.

    """
    if isinstance(value, dict):
        return {key: _types(member) for key, member in value.items()}
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, *(_types(member) for member in value)]
    return type(value).__name__


@pytest.mark.parametrize(
    ("transformer", "arguments", "option", "place", "takes", "whole"), _NUMBER_OPTIONS, ids=_NUMBER_OPTION_IDS
)
def test_a_number_option_takes_numpy_numbers_and_stores_a_plain_int_or_float(
    transformer: type[Transformer], arguments: dict[str, Any], option: str, place: str, takes: str, whole: int
) -> None:
    # REGRESSION: every number option takes an integer of any kind, numpy's
    # included, and every option that takes a fraction takes a number of any
    # kind, and each stores a plain int or float. CountEncoder refused numpy
    # integers, the other options that take a fraction refused numpy integers
    # and numpy floats other than float64, each with a message that said the
    # value is not a number or not an integer, and CountEncoder kept an
    # IntEnum member or a numpy float64 as given, which params() and repr
    # then showed.
    def build(value: Any) -> Transformer:
        return transformer(**arguments, **{option: _PLACES[place](value)})

    if (transformer, option) == (CountEncoder, "handle_unknown"):
        refusal: tuple[type[Exception], str] = (
            ValueError,
            "must be an integer or one of ['error', 'return_nan', 'value']",
        )
    else:
        refusal = (TypeError, "must be an integer" if takes == "integer" else "must be a number")
    for make in _INTEGER_KINDS:
        plain: Transformer = build(float(whole) if takes == "number" else whole)
        given: Transformer = build(make(whole))
        assert given.params() == plain.params(), make
        assert _types(given.params()) == _types(plain.params()), make
        assert repr(given) == repr(plain)
        assert json.dumps(given.params()) == json.dumps(plain.params())
    for make in _FLOAT_KINDS:
        value: Any = make(whole)
        if takes == "integer":
            message: str = f"{transformer.__name__}: {option} {refusal[1]}, got {value!r}"
            with pytest.raises(refusal[0], match=f"^{re.escape(message)}$"):
                build(value)
            continue
        plain = build(float(whole))
        given = build(value)
        assert given.params() == plain.params(), make
        assert _types(given.params()) == _types(plain.params()), make
        assert repr(given) == repr(plain)
    for make in _NOT_NUMBERS:
        value = make(whole)
        message = f"{transformer.__name__}: {option} {refusal[1]}, got {value!r}"
        with pytest.raises(refusal[0], match=f"^{re.escape(message)}$"):
            build(value)


@pytest.mark.parametrize(
    ("transformer", "arguments", "option", "place", "takes", "whole"), _NUMBER_OPTIONS, ids=_NUMBER_OPTION_IDS
)
def test_a_number_option_refuses_a_value_it_cannot_hold_with_a_message_true_for_the_value(
    transformer: type[Transformer], arguments: dict[str, Any], option: str, place: str, takes: str, whole: int
) -> None:
    # REGRESSION: a number whose nearest f64 is infinite or 0 though the
    # number is neither is a ValueError that says it is outside the range of
    # f64. 10**400 raised OverflowError for every "number" option other than
    # a quantile.
    def build(value: Any) -> Transformer:
        return transformer(**arguments, **{option: _PLACES[place](value)})

    name: str = f"{transformer.__name__}: {option}"
    # The whole number is accepted, so each refusal below comes from the value.
    build(whole)
    if takes != "number":
        # The kernels read an integer as an int64.
        for value in (2**63, -(2**63) - 1, np.uint64(2**63), 10**400, -(10**400)):
            message: str = f"{name} must be an integer from -2**63 to 2**63 - 1, got {value!r}"
            with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
                build(value)
    if takes == "integer":
        return
    outside: list[Any] = [fractions.Fraction(10**400), fractions.Fraction(1, 10**400), fractions.Fraction(-1, 10**400)]
    if takes == "number":
        outside += [10**400, -(10**400)]
    for value in outside:
        with pytest.raises(ValueError, match=f"^{re.escape(f'{name} is outside the range of f64, got {value!r}')}$"):
            build(value)
    # A value that is not finite gets the option's own message, which names it.
    for value in (math.nan, math.inf, -math.inf, np.float32("nan"), np.float64("inf")):
        with pytest.raises(ValueError, match=f"^{re.escape(name)} must ") as refused:
            build(value)
        text: str = str(refused.value)
        assert text.endswith((f"got {value!r}", f"got {_PLACES[place](value)!r}")), text


def test_a_number_is_read_as_its_nearest_f64_and_refused_only_where_that_is_infinite_or_0() -> None:
    largest: float = float.fromhex("0x1.fffffffffffffp+1023")
    smallest: float = float.fromhex("0x0.0000000000001p-1022")
    # The numbers halfway between the largest f64 and 2**1024, and between 0
    # and the smallest f64, round to even: to infinity and to 0.
    halfway_up: int = 2**1024 - 2**970
    halfway_down: fractions.Fraction = fractions.Fraction(1, 2**1075)
    assert fractions.Fraction(largest) + fractions.Fraction(2**970) == halfway_up
    assert fractions.Fraction(smallest) / 2 == halfway_down
    beyond: fractions.Fraction = fractions.Fraction(1, 2**1200)
    held: list[tuple[Any, float]] = [
        (halfway_up - 1, largest),
        (-(halfway_up - 1), -largest),
        (halfway_down + beyond, smallest),
        (-halfway_down - beyond, -smallest),
        (fractions.Fraction(0), 0.0),
    ]
    for value, nearest in held:
        threshold: float = Binarizer(columns=["x"], threshold=value).threshold
        assert type(threshold) is float
        assert threshold == nearest
    outside: list[Any] = [halfway_up, -halfway_up, halfway_down, -halfway_down]
    for value in outside:
        message: str = f"Binarizer: threshold is outside the range of f64, got {value!r}"
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            Binarizer(columns=["x"], threshold=value)


def test_the_number_option_table_names_every_number_option_of_every_transformer() -> None:
    named: set[tuple[type[Transformer], str]] = {
        (transformer, parameter.name)
        for transformer in _TRANSFORMERS
        for parameter in inspect.signature(transformer).parameters.values()
        if "int" in str(parameter.annotation) or "float" in str(parameter.annotation)
    }
    assert named == {(transformer, option) for transformer, _, option, _, _, _ in _NUMBER_OPTIONS}


def _subclassed_strings(value: Any) -> list[Any]:
    """Find the strings whose type is a subclass of str in nested dicts, lists and tuples.

    Args:
        value: The value to search, dict keys included.

    Returns:
        Every such string, in the order found.

    """
    if isinstance(value, str):
        return [] if type(value) is str else [value]
    if isinstance(value, dict):
        return [found for pair in value.items() for found in _subclassed_strings(pair)]
    if isinstance(value, (list, tuple)):
        return [found for item in value for found in _subclassed_strings(item)]
    return []


# Every transformer class the package exports.
_TRANSFORMERS: list[type[Transformer]] = sorted(
    (
        each
        for each in vars(fast_feature_transform).values()
        if isinstance(each, type) and issubclass(each, Transformer) and each is not Transformer
    ),
    key=lambda each: each.__name__,
)


def _named_arguments(transformer: type[Transformer], name: Callable[[str], Any]) -> dict[str, Any]:
    """Build constructor arguments that pass a transformer every kind of name it takes.

    Args:
        transformer: The transformer class.
        name: Makes each name from its value.

    Returns:
        The arguments.

    """
    if transformer is Cast:
        return {"types": {name("price"): "f32", name("device"): "utf8"}}
    if transformer is GroupAgg:
        return {"key": name("device"), "aggs": {name("price"): ["mean", "max"], name("source"): ["count"]}}
    arguments: dict[str, Any] = {"columns": [name("device"), name("source")]}
    parameters = inspect.signature(transformer).parameters
    if "target" in parameters:
        arguments["target"] = name("price")
    if "min_group_name" in parameters:
        arguments["min_group_name"] = name("rare")
    return arguments


@pytest.mark.parametrize("name", NAME_KINDS, ids=NAME_KIND_IDS)
def test_every_name_a_transformer_takes_is_stored_as_the_plain_string(name: Callable[[str], Any]) -> None:
    # REGRESSION: a column name, a target, the GroupAgg key, min_group_name
    # and the keys of Cast and GroupAgg given as a str subclass are stored as
    # the plain strings they equal. They used to be kept as given, so repr
    # and params() showed an Enum member, and a pickle loaded only where the
    # caller's class could be imported.
    for transformer in _TRANSFORMERS:
        given: Transformer = transformer(**_named_arguments(transformer, name))
        plain: Transformer = transformer(**_named_arguments(transformer, str))
        assert _subclassed_strings(vars(given)) == [], transformer.__name__
        assert repr(given) == repr(plain)


def _named_pipeline(name: Callable[[str], Any]) -> Pipeline:
    """Build a pipeline nested three deep whose step names ``name`` makes.

    Args:
        name: Makes each step name from its value.

    Returns:
        The unfitted pipeline.

    """
    inner: Pipeline = Pipeline([(name("label"), LabelEncoder(columns=["device"]))])
    outer: Pipeline = Pipeline([(name("inner"), inner), (name("scale"), StandardScaler(columns=["price"]))])
    return Pipeline([(name("outer"), outer), (name("target"), TargetEncoder(target="price", columns=["source"]))])


def _fitted_attributes(pipeline: Pipeline, prefix: str = "") -> dict[str, Any]:
    """Read every fitted attribute of every transformer in a pipeline.

    Args:
        pipeline: A fitted pipeline.
        prefix: The dotted step names above this pipeline.

    Returns:
        Each attribute's value, by dotted step name and attribute name.

    """
    found: dict[str, Any] = {}
    for step_name, step in pipeline.steps:
        if isinstance(step, Pipeline):
            found.update(_fitted_attributes(step, f"{prefix}{step_name}."))
            continue
        for attribute in dir(type(step)):
            if attribute.endswith("_") and isinstance(getattr(type(step), attribute), property):
                found[f"{prefix}{step_name}.{attribute}"] = getattr(step, attribute)
    assert [type(step_name) for step_name, _ in pipeline.steps] == [str] * len(pipeline)
    return found


@pytest.mark.parametrize("name", NAME_KINDS, ids=NAME_KIND_IDS)
def test_a_step_name_given_as_a_str_subclass_is_stored_as_the_plain_string(
    name: Callable[[str], Any], train_files: list[str]
) -> None:
    # REGRESSION: a step name given as a str subclass is stored as the plain
    # string it equals. A nested step's stage name is built by formatting the
    # step names, and an Enum with a str mixin formats as "EnumName.outer",
    # so every fitted attribute of a nested step raised EngineError "no stage
    # named 'EnumName.outer.EnumName.inner.EnumName.label' in this pipeline".
    plain: Pipeline = _named_pipeline(str).fit(train_files)
    expected: dict[str, Any] = _fitted_attributes(plain)
    assert list(expected) == [
        "outer.inner.label.label_maps_",
        "outer.scale.mean_",
        "outer.scale.n_samples_seen_",
        "outer.scale.scale_",
        "outer.scale.var_",
        "target.null_values_",
        "target.prior_",
        "target.values_",
    ]
    given: Pipeline = _named_pipeline(name).fit(train_files)
    assert given.stages_json() == plain.stages_json()
    for pipeline in (given, pickle.loads(pickle.dumps(given))):
        assert _fitted_attributes(pipeline) == expected
        assert repr(pipeline) == repr(plain)
        outer = pipeline[name("outer")]
        assert isinstance(outer, Pipeline)
        inner = outer[name("inner")]
        assert isinstance(inner, Pipeline)
        encoder = inner[name("label")]
        assert isinstance(encoder, LabelEncoder)
        assert encoder.vocab_size("device") == len(expected["outer.inner.label.label_maps_"]["device"]) + 1
        with pytest.raises(RuntimeError, match=r"^Pipeline 'outer' is a step of a larger pipeline"):
            outer.stages_json()
        with pytest.raises(RuntimeError, match=r"^Pipeline 'outer\.inner' is a step of a larger pipeline"):
            inner.stages_json()
    # An error that shows a step name shows the plain string.
    with pytest.raises(ValueError, match=r"^duplicate step name 'label'$"):
        Pipeline([("label", Select(columns=["device"])), (name("label"), Select(columns=["device"]))])
    with pytest.raises(ValueError, match=r"^invalid step name 'a\.b'"):
        Pipeline([(name("a.b"), Select(columns=["device"]))])
    a_class: Any = Select
    with pytest.raises(TypeError, match=r"^step 'label' must be a Transformer or Pipeline instance"):
        Pipeline([(name("label"), a_class)])


# Loads each pickled case in an interpreter that cannot import the modules
# named after the file of cases, and prints what each loaded object answers.
_LOAD_IN_A_CHILD: str = """
import importlib.util
import json
import pickle
import sys

assert [importlib.util.find_spec(module) for module in sys.argv[2:]] == [None] * len(sys.argv[2:])
answers = []
with open(sys.argv[1], "rb") as cases:
    for payload, record in pickle.load(cases):
        try:
            loaded = pickle.loads(payload)
        except Exception as error:
            answers.append([type(error).__name__, str(error)])
            continue
        answers.append([repr(loaded), None if record is None else repr(loaded.transform_dict(record))])
print(json.dumps(answers))
"""


def test_a_pickle_of_names_given_as_str_subclasses_loads_where_their_class_is_not_defined(
    train_files: list[str], tmp_path: Path
) -> None:
    # REGRESSION: a pickle of a transformer or pipeline given its names as a
    # str subclass holds only plain strings. It used to hold the subclass, so
    # it loaded only in an interpreter that could import the caller's class.
    record: dict[str, Any] = {"device": "desk", "source": "a", "price": 1.0}
    cases: list[tuple[bytes, dict[str, Any] | None]] = []
    expected: list[list[str | None]] = []
    fitted: list[Callable[[Callable[[str], Any]], Transformer | Pipeline]] = [
        _named_pipeline,
        lambda name: TargetEncoder(target=name("price"), columns=[name("source")]),
        lambda name: GroupAgg(key=name("device"), aggs={name("price"): ["mean"]}),
        lambda name: CountEncoder(columns=[name("device")], min_group_size=2, min_group_name=name("rare")),
        lambda name: Cast({name("price"): "f32"}),
    ]
    for name in NAME_KINDS:
        for transformer in _TRANSFORMERS:
            cases.append((pickle.dumps(transformer(**_named_arguments(transformer, name))), None))
            expected.append([repr(transformer(**_named_arguments(transformer, str))), None])
        for make in fitted:
            cases.append((pickle.dumps(make(name).fit(train_files)), record))
            plain: Transformer | Pipeline = make(str).fit(train_files)
            expected.append([repr(plain), repr(plain.transform_dict(record))])
    path: Path = tmp_path / "cases.pickle"
    path.write_bytes(pickle.dumps(cases))
    modules: list[str] = sorted({kind.__module__ for kind in NAME_KINDS})
    command: list[str] = [sys.executable, "-c", _LOAD_IN_A_CHILD, str(path), *modules]
    child = subprocess.run(command, check=True, capture_output=True, text=True, cwd=tmp_path)  # nosec B603
    assert json.loads(child.stdout) == expected


def test_threads_are_validated_and_accepted_everywhere(train_files: list[str], tmp_path: Path) -> None:
    for threads in (-1, 2**32):
        with pytest.raises(ValueError, match=r"threads must be an integer from 0 to 4294967295 \(0 uses all cores\)"):
            _nested().fit(train_files, threads=threads)
    encoder: LabelEncoder = LabelEncoder(columns=["device"]).fit(train_files, threads=1)
    assert encoder.label_maps_["device"]["mob"] == MOB_INDEX
    pipeline: Pipeline = _nested().fit(train_files, threads=2)
    pipeline.save(tmp_path / "artifact")
    for threads in (-1, 2**32):
        with pytest.raises(ValueError, match="threads must be an integer from 0 to 4294967295"):
            Pipeline.load(tmp_path / "artifact", threads=threads)
        with pytest.raises(ValueError, match="threads must be an integer from 0 to 4294967295"):
            fast_feature_transform.parquet_to_memmap(train_files, threads=threads)
    assert Pipeline.load(tmp_path / "artifact", threads=1).transform_dict({"device": "tab", "source": "b"}) == {
        "device": 3,
        "source": 2,
    }


def test_fit_refuses_a_temp_dir_that_does_not_exist(train_files: list[str], tmp_path: Path) -> None:
    """A temp_dir that does not exist is refused before the fit starts.

    REGRESSION: the engine opens temp_dir only when the fit first spills, so a
    typo used to pass on small data and fail on data big enough to spill.
    """
    with pytest.raises(ValueError, match="temp_dir must be an existing directory"):
        _nested().fit(train_files, temp_dir=tmp_path / "missing")
    assert _nested().fit(train_files, temp_dir=tmp_path).transform_dict({"device": "tab", "source": "b"})


def test_an_empty_temp_dir_means_the_system_temporary_directory(train_files: list[str]) -> None:
    # An empty string for temp_dir fits as None does, in a Pipeline and in a
    # transformer alone: only a directory that is named has to exist.
    record: dict[str, Any] = {"device": "tab", "source": "b"}
    expected: dict[str, Any] = _nested().fit(train_files).transform_dict(record)
    assert _nested().fit(train_files, temp_dir="").transform_dict(record) == expected
    column: dict[str, Any] = {"device": "tab"}
    alone: dict[str, Any] = LabelEncoder(columns=["device"]).fit(train_files).transform_dict(column)
    assert LabelEncoder(columns=["device"]).fit(train_files, temp_dir="").transform_dict(column) == alone
    # A str subclass is read by its text, so an empty one means the same.
    empty: Any = enum.Enum("Empty", {"NAME": ""}, type=str).NAME
    assert _nested().fit(train_files, temp_dir=empty).transform_dict(record) == expected


def test_a_temp_dir_whose_comparison_has_no_truth_value_gets_the_temp_dir_type_error(
    train_files: list[str], tmp_path: Path
) -> None:
    # REGRESSION: only a str is compared with the empty string that means the
    # system temporary directory. A numpy array of two paths used to raise
    # numpy's ValueError about an array's truth value, which names no argument.
    paths: Any = np.array([str(tmp_path), str(tmp_path)])
    with pytest.raises(TypeError, match="^temp_dir must be a str or os.PathLike, got ndarray$"):
        _nested().fit(train_files, temp_dir=paths)


def test_pipeline_indexing_length_and_repr(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested()
    assert len(pipeline) == 2
    assert pipeline[0] is pipeline["features"]
    assert pipeline[-1] is pipeline["encode"]
    with pytest.raises(KeyError):
        pipeline["nope"]
    with pytest.raises(IndexError):
        pipeline[5]
    assert repr(Select(columns=["a"])) == "Select(columns=['a'])"
    assert repr(LabelEncoder()) == "LabelEncoder(columns=None, min_count=1)"
    assert repr(pipeline).startswith("Pipeline(steps=[('features', Pipeline(steps=[('select', Select(")


class _Position:
    """A value that operator.index reads as 1 and that is not an int."""

    def __index__(self) -> int:
        """Read the value as an index.

        Returns:
            1.

        """
        return 1


def test_a_pipeline_takes_any_value_operator_index_takes_as_an_index() -> None:
    # REGRESSION: a pipeline's index is any value that operator.index takes,
    # read as a list reads it. Only an int used to be one: a numpy integer was
    # looked up as a step name and raised KeyError.
    pipeline: Pipeline = Pipeline([(name, Select(columns=["a"])) for name in ("first", "second", "third")])
    steps: list[Any] = [step for _, step in pipeline.steps]
    # A bool is an index as before, so True is the second step.
    for key in (np.int64(0), np.int8(-1), np.uint64(2), np.array(1), _Position(), True, False):
        assert pipeline[key] is steps[operator.index(key)], key
    with pytest.raises(IndexError):
        pipeline[np.int64(3)]
    # numpy's bool, a float and an array of integers are refused by
    # operator.index, and so are neither an index nor a step name.
    for not_an_index in (np.True_, 1.0, np.array([0, 1])):
        with pytest.raises(KeyError):
            pipeline[not_an_index]  # ty: ignore[invalid-argument-type]


def test_nested_pipeline_pickle_stores_the_manifest_once(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    payload: bytes = pickle.dumps(pipeline)
    assert payload.count(b'"schema_version"') == 1
    restored: Pipeline = pickle.loads(payload)
    assert restored.transform_dict({"device": "mob", "source": "a"}) == {"device": MOB_INDEX, "source": 1}
    encoder = restored["encode"]
    assert isinstance(encoder, LabelEncoder)
    assert encoder.label_maps_["device"]["mob"] == MOB_INDEX
    # The nested pipeline restored inside the root shares the root's handle.
    features = restored["features"]
    assert isinstance(features, Pipeline)
    assert features._binding[0] is restored._binding[0]


def test_ownership_is_known_without_parsing_the_manifest(train_files: list[str]) -> None:
    standalone: LabelEncoder = LabelEncoder(columns=["device"]).fit(train_files)
    assert standalone._require_binding()[2] is True
    bound = _nested().fit(train_files)["encode"]
    assert isinstance(bound, LabelEncoder)
    assert bound._require_binding()[2] is False
    restored: LabelEncoder = pickle.loads(pickle.dumps(standalone))
    assert restored._require_binding()[2] is True
    assert restored.transform_dict({"device": "mob"}) == {"device": MOB_INDEX}


class _Interleaved(LabelEncoder):
    """A LabelEncoder that calls ``hook`` before each attribute write and ``after`` after it.

    Another thread can run between any two attribute writes, and between a
    write and the code that follows it. The hooks run there in the writing
    thread, so the interleaving is forced rather than hoped for. They are
    class attributes, so copies and pickles carry none of them, and both
    are off while either runs.
    """

    hook: ClassVar[Callable[[str, Any], None] | None] = None
    after: ClassVar[Callable[[str, Any], None] | None] = None

    @override
    def __setattr__(self, name: str, value: Any) -> None:
        cls = type(self)
        hook, after = cls.hook, cls.after
        cls.hook = cls.after = None
        try:
            if hook is not None:
                hook(name, value)
            super().__setattr__(name, value)
            if after is not None:
                after(name, value)
        finally:
            cls.hook, cls.after = hook, after


def _outcome(read: Callable[[], object]) -> object:
    try:
        return read()
    except (RuntimeError, KeyError) as error:
        return f"{type(error).__name__}: {error}"


@pytest.mark.parametrize(
    ("first", "then"),
    [("alone", "alone"), ("alone", "held"), ("held", "alone"), ("held", "held"), ("alone", "beside")],
    ids=[
        "standalone refit",
        "standalone to a pipeline step",
        "pipeline step to standalone",
        "pipeline refit",
        "standalone to a pipeline whose other step has its stage name",
    ],
)
def test_a_thread_sees_the_old_fit_or_the_new_one_between_any_two_writes_of_a_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, then: str
) -> None:
    old: Path = tmp_path / "old.parquet"
    new: Path = tmp_path / "new.parquet"
    pq.write_table(pa.table({"u": ["a", "b"], "v": ["p", "p"]}), old)
    pq.write_table(pa.table({"u": ["b", "c"], "v": ["q", "r"]}), new)
    record: dict[str, object] = {"u": "b", "v": "q"}
    encoder: _Interleaved = _Interleaved(columns=["u"])
    owners: dict[str, Pipeline | _Interleaved] = {
        "alone": encoder,
        "held": Pipeline([("enc", encoder)]),
        # Standalone, the stage name is the class name: "_interleaved".
        "beside": Pipeline([("enc", encoder), ("_interleaved", LabelEncoder(columns=["v"]))]),
    }
    owners[first].fit([old])

    def read() -> list[object]:
        twin: LabelEncoder = copy.copy(encoder)
        deep: LabelEncoder = copy.deepcopy(encoder)
        restored: LabelEncoder = pickle.loads(pickle.dumps(encoder))
        return [
            _outcome(lambda: encoder.transform_dict(record)),
            _outcome(lambda: twin.transform_dict(record)),
            _outcome(lambda: deep.transform_dict(record)),
            _outcome(lambda: restored.transform_dict(record)),
            _outcome(lambda: encoder.label_maps_),
            _outcome(lambda: encoder.vocab_size("u")),
        ]

    before: list[object] = read()
    seen: list[list[object]] = []
    monkeypatch.setattr(_Interleaved, "hook", lambda name, value: seen.append(read()))
    owners[then].fit([new])
    monkeypatch.setattr(_Interleaved, "hook", None)
    assert encoder._state_cache is None  # the refit released the state the probes read
    after: list[object] = read()
    assert before[4] == {"u": {"a": 1, "b": 2}}
    assert after[4] == {"u": {"b": 1, "c": 2}}
    assert seen
    for answers in seen:
        for answer, old_answer, new_answer in zip(answers, before, after, strict=True):
            assert answer in (old_answer, new_answer)


@pytest.mark.parametrize("held", [False, True], ids=["standalone", "held by a pipeline"])
@pytest.mark.parametrize("when", ["while the state is read", "before the read stores it", "after the read stores it"])
def test_a_fitted_attribute_read_that_a_refit_overtakes_leaves_no_stale_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: bool, when: str
) -> None:
    old: Path = tmp_path / "old.parquet"
    new: Path = tmp_path / "new.parquet"
    pq.write_table(pa.table({"u": ["a", "b"]}), old)
    pq.write_table(pa.table({"u": ["b", "c"]}), new)
    encoder: _Interleaved = _Interleaved(columns=["u"])
    owner: Pipeline | _Interleaved = Pipeline([("enc", encoder)]) if held else encoder
    owner.fit([old])
    refits: list[str] = []

    def refit() -> None:
        if not refits:
            refits.append(when)
            owner.fit([new])

    if when == "while the state is read":
        # The C++ core lets other threads run while it reads the state.
        handle, stage, standalone = encoder._require_binding()

        def stage_state(name: str) -> str:
            refit()
            return handle.stage_state(name)

        reading: Any = SimpleNamespace(stage_state=stage_state)
        encoder._bind(reading, stage, standalone=standalone)
    else:

        def refit_at_the_store(name: str, value: Any) -> None:
            if name == "_state_cache" and value is not None:
                refit()

        monkeypatch.setattr(
            _Interleaved, "hook" if when == "before the read stores it" else "after", refit_at_the_store
        )
    # The read began before the refit, so it answers for the old fit; the
    # next one answers for the new fit.
    assert encoder.label_maps_ == {"u": {"a": 1, "b": 2}}
    assert refits
    assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}


def test_a_fitted_attribute_read_that_binding_the_next_step_overtakes_leaves_no_stale_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Rebind a transformer to another stage on the same handle. The
    # cache has to distinguish stages as well as handles.
    path: Path = tmp_path / "u.parquet"
    pq.write_table(pa.table({"u": ["a", "b"]}), path)
    encoder: _Interleaved = _Interleaved(columns=["u"])
    Pipeline([("first", encoder), ("text", Cast({"u": "utf8"})), ("second", encoder)]).fit([path])
    handle: _core.FittedPipeline = encoder._require_handle()
    encoder._bind(handle, "first", standalone=False)
    binds: list[str] = []

    def bind_the_second_step_before_the_read_stores(name: str, value: Any) -> None:
        if name == "_state_cache" and value is not None and not binds:
            binds.append(name)
            encoder._bind(handle, "second", standalone=False)

    monkeypatch.setattr(_Interleaved, "hook", bind_the_second_step_before_the_read_stores)
    assert encoder.label_maps_ == {"u": {"a": 1, "b": 2}}
    assert binds
    assert encoder.label_maps_ == {"u": {"1": 1, "2": 2}}


class _RefitsAtARead:
    """A transformer mixin whose ``at``-th read of ``_binding`` runs ``refit`` right after the read.

    The read returns the binding from before the refit, as a read does when
    another thread fits the transformer again right after it, so the
    interleaving is forced rather than hoped for. ``refit`` and ``at`` are
    class attributes, and the read clears ``refit`` before it runs it.
    """

    refit: ClassVar[Callable[[], object] | None] = None
    at: ClassVar[int] = 0

    @override
    def __getattribute__(self, name: str) -> Any:
        value: Any = super().__getattribute__(name)
        refit = _RefitsAtARead.refit
        if name == "_binding" and refit is not None:
            _RefitsAtARead.at -= 1
            if _RefitsAtARead.at == 0:
                _RefitsAtARead.refit = None
                refit()
        return value


# The transformers whose fitted state is learned from the numbers of "x"; the
# others learn it from the categories of "c".
_NUMERIC: tuple[type[Transformer], ...] = (
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    SplineTransformer,
    StandardScaler,
)


class _KeyText:
    """A dict key that is not a str and finds the str it holds, as that str would."""

    def __init__(self, text: str) -> None:
        self.text: str = text

    @override
    def __hash__(self) -> int:
        return hash(self.text)

    @override
    def __eq__(self, other: object) -> bool:
        return other == self.text

    @override
    def __repr__(self) -> str:
        return f"_KeyText({self.text!r})"


def _fitted_readers(transformer: type[Transformer]) -> dict[str, Callable[[Transformer], object]]:
    """Name each fitted attribute of a transformer class, with a call that reads it.

    Args:
        transformer: The transformer class.

    Returns:
        The calls, by name.

    """
    readers: dict[str, Callable[[Transformer], object]] = {
        name: operator.attrgetter(name)
        for name in dir(transformer)
        if name.endswith("_") and isinstance(getattr(transformer, name), property)
    }
    if transformer is LabelEncoder:
        # Both fits encode "c"; only the new one encodes "d".
        for column in ("c", "d", _KeyText("d")):
            readers[f"vocab_size({column!r})"] = operator.methodcaller("vocab_size", column)
    return readers


_FITTED_TRANSFORMERS: list[type[Transformer]] = [each for each in _TRANSFORMERS if _fitted_readers(each)]


def _refit_arguments(transformer: type[Transformer]) -> dict[str, Any]:
    """Build constructor arguments that fit a transformer on both files of the refit test.

    Args:
        transformer: The transformer class.

    Returns:
        The arguments.

    """
    if transformer is GroupAgg:
        return {"key": "c", "aggs": {"x": ["mean"]}}
    if transformer is LabelEncoder:
        return {}  # every utf8 column, so the new fit encodes "d" and the old one does not
    if transformer in _NUMERIC:
        return {"columns": ["x"]}
    if "target" in inspect.signature(transformer).parameters:
        return {"columns": ["c"], "target": "y"}
    return {"columns": ["c"]}


def _answer(read: Callable[[Any], object], subject: object) -> str:
    """Read once, and give the answer or the RuntimeError or KeyError raised, as text.

    Args:
        read: Reads from the subject.
        subject: A transformer or a pipeline.

    Returns:
        The repr of what _outcome gives.

    """
    return repr(_outcome(lambda: read(subject)))


def _fit(subject: Transformer, path: Path, then: str) -> object:
    """Fit a transformer on its own, or as the step "moved" of a new pipeline, which changes its stage name.

    Args:
        subject: The transformer.
        path: The file to fit it on.
        then: "standalone" or "step".

    Returns:
        What fit returns.

    """
    if then == "standalone":
        return subject.fit([path], threads=1)
    return Pipeline([("moved", subject)]).fit([path], threads=1)


def _read_with_a_refit(
    subject: Transformer, read: Callable[[Transformer], object], path: Path, then: str, at: int
) -> str | None:
    """Read once, fitting the transformer again right after its ``at``-th read of the binding.

    Args:
        subject: A transformer of a class that _RefitsAtARead is mixed into.
        read: Reads a fitted attribute.
        path: The file of the second fit.
        then: How the second fit binds the transformer, as _fit takes it.
        at: Which read of the binding the refit follows.

    Returns:
        The answer as _answer gives it, or None when the read made fewer
        reads of the binding.

    """
    refits: list[object] = []
    _RefitsAtARead.at = at
    _RefitsAtARead.refit = lambda: refits.append(_fit(subject, path, then))
    try:
        answer: str = _answer(read, subject)
    finally:
        _RefitsAtARead.refit = None
    return answer if refits else None


@pytest.mark.parametrize("then", ["standalone", "step"], ids=["refit on its own", "refit as a pipeline step"])
@pytest.mark.parametrize("transformer", _FITTED_TRANSFORMERS, ids=[each.__name__ for each in _FITTED_TRANSFORMERS])
def test_every_fitted_attribute_takes_the_fit_it_answers_for_from_one_read_of_the_binding(
    tmp_path: Path, transformer: type[Transformer], then: str
) -> None:
    # REGRESSION: a fitted attribute takes the handle, the stage name and the
    # state from one read of the binding, so a refit on another thread right
    # after that read leaves the answer for the old fit. data_range_ used to
    # read data_max_ and data_min_ one after the other and answered with one
    # from each fit. vocab_size, asked for a column the old fit did not
    # encode, used to give the new fit's whole answer after its first read
    # had taken the old fit's binding.
    old: Path = tmp_path / "old.parquet"
    new: Path = tmp_path / "new.parquet"
    pq.write_table(
        pa.table({"c": ["a", "b", "a", "b"], "x": [0.0, 1.0, 2.0, 4.0], "y": [0.0, 1.0, 1.0, 0.0], "d": [1, 2, 3, 4]}),
        old,
    )
    pq.write_table(
        pa.table(
            {
                "c": ["b", "c", "c", "d", None],
                "x": [10.0, 20.0, 40.0, 110.0, 70.0],
                "y": [1.0, 0.0, 1.0, 1.0, 1.0],
                "d": ["p", "q", "p", "r", "q"],
            }
        ),
        new,
    )
    refitted: type[Transformer] = type(f"Refitted{transformer.__name__}", (_RefitsAtARead, transformer), {})
    arguments: dict[str, Any] = _refit_arguments(transformer)
    for name, read in _fitted_readers(transformer).items():
        old_answer: str = _answer(read, refitted(**arguments).fit([old], threads=1))
        fresh: Transformer = refitted(**arguments)
        _fit(fresh, new, then)
        new_answer: str = _answer(read, fresh)
        assert old_answer != new_answer, name
        for warm in (False, True):
            at: int = 1
            while True:
                subject: Transformer = refitted(**arguments).fit([old], threads=1)
                if warm:
                    _answer(read, subject)  # fills the cache of the old fit's state
                answer: str | None = _read_with_a_refit(subject, read, new, then, at)
                if answer is None:
                    break
                # The first read of the binding fixes the fit; a refit after a
                # later read leaves the answer whole for one of the two.
                assert answer == old_answer if at == 1 else answer in (old_answer, new_answer), (name, warm, at)
                at += 1
            assert at > 1, (name, warm)  # the read took the binding at least once


class _RefittedLabelEncoder(_RefitsAtARead, LabelEncoder):
    """A LabelEncoder whose reads of the binding can run a refit, as _RefitsAtARead describes."""


def test_vocab_size_takes_the_handle_and_the_stage_name_from_one_read_of_the_binding(tmp_path: Path) -> None:
    # In the old fit, the step named as the encoder is named in the new fit
    # encodes the same column, through a Cast that turns the codes into text,
    # and keeps one of their three values. A handle of one fit with the stage
    # name of the other would answer with that step's vocabulary, 2, rather
    # than raise the error that sends vocab_size to the state of one fit.
    old: Path = tmp_path / "old.parquet"
    new: Path = tmp_path / "new.parquet"
    pq.write_table(pa.table({"c": ["a", "b", "a", "e"]}), old)
    pq.write_table(pa.table({"c": ["b", "c"]}), new)
    read: Callable[[Transformer], object] = operator.methodcaller("vocab_size", "c")
    at: int = 1
    while True:
        encoder: _RefittedLabelEncoder = _RefittedLabelEncoder(columns=["c"])
        text: Cast = Cast({"c": "utf8"})
        Pipeline([("encode", encoder), ("text", text), ("moved", LabelEncoder(columns=["c"], min_count=2))]).fit(
            [old], threads=1
        )
        answer: str | None = _read_with_a_refit(encoder, read, new, "step", at)
        if answer is None:
            break
        # 4 for the old fit (a, b, e), 3 for the new one (b, c).
        assert answer == "4" if at == 1 else answer in ("4", "3"), at
        at += 1
    assert at > 1


def test_generator_steps_are_materialized_before_validation() -> None:
    pipeline: Pipeline = Pipeline((name, Select(columns=["a"])) for name in ("s", "t"))
    assert len(pipeline) == 2
    assert [name for name, _ in pipeline.steps] == ["s", "t"]


def test_unpickled_root_binds_on_any_public_path(train_files: list[str]) -> None:
    restored: Pipeline = pickle.loads(pickle.dumps(_nested().fit(train_files)))
    encoder = restored.steps[1][1]  # the public attribute, not __getitem__
    assert isinstance(encoder, LabelEncoder)
    assert encoder.label_maps_["device"]["mob"] == MOB_INDEX
    features = restored.steps[0][1]
    assert isinstance(features, Pipeline)
    assert features._binding[0] is restored._binding[0]


def test_unpickled_root_binds_safely_under_concurrent_first_use(train_files: list[str]) -> None:
    payload: bytes = pickle.dumps(_nested().fit(train_files))
    record: dict[str, object] = {"device": "mob", "source": "a"}
    for _ in range(20):
        restored: Pipeline = pickle.loads(payload)

        def probe(index: int, restored: Pipeline = restored) -> object:
            if index % 2 == 0:
                return restored.transform_dict(record)["device"]
            encoder = restored["encode"]
            assert isinstance(encoder, LabelEncoder)
            return encoder.vocab_size("device")

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(probe, range(16)))
        assert results == [MOB_INDEX, 4] * 8
        features = restored["features"]
        assert isinstance(features, Pipeline)
        assert features._binding[0] is restored._binding[0]


class _BindsAtARead(Pipeline):
    """A Pipeline whose next read of the attribute named by ``bind_at`` binds it.

    The read returns the value from before the bind, as a read does when
    another thread binds the pipeline right after it, so the interleaving is
    forced rather than hoped for. ``bind_at`` is a class attribute, so a
    pickle carries none of it, and the read clears it before it binds.
    """

    bind_at: ClassVar[str | None] = None

    @override
    def __getattribute__(self, name: str) -> Any:
        value: Any = super().__getattribute__(name)
        cls = type(self)
        if name == cls.bind_at:
            cls.bind_at = None
            self._ensure_bound()
        return value


@pytest.mark.parametrize("bind_at", ["_binding", "_steps"])
def test_a_pickle_of_an_unpickled_pipeline_stays_fitted_whichever_read_its_first_use_binds_it_at(
    train_files: list[str], bind_at: str
) -> None:
    restored = pickle.loads(pickle.dumps(_BindsAtARead(_nested().steps).fit(train_files)))
    assert isinstance(restored, _BindsAtARead)
    _BindsAtARead.bind_at = bind_at
    try:
        payload: bytes = pickle.dumps(restored)
    finally:
        _BindsAtARead.bind_at = None
    assert restored._binding[2] is None  # the read bound it
    again = pickle.loads(payload)
    assert again.transform_dict({"device": "mob", "source": "a"}) == {"device": MOB_INDEX, "source": 1}


def test_pickle_after_refit_serializes_the_current_fit(train_files: list[str], tmp_path: Path) -> None:
    outer: Pipeline = _nested().fit(train_files)
    inner = outer["features"]
    assert isinstance(inner, Pipeline)
    pickle.dumps((inner, outer))  # pickles the nested pipeline before the root
    other: Path = tmp_path / "other.parquet"
    pq.write_table(pa.table({"device": ["zzz", "desk"], "source": ["a", "b"]}), other)
    outer.fit([str(other)])
    restored: Pipeline = pickle.loads(pickle.dumps(inner))
    assert isinstance(restored["select"], Select)  # binds the view to its artifact
    handle = restored._binding[0]
    assert handle is not None
    assert json.loads(handle.manifest_json())["ops"][1]["state"]["label_maps"]["device"] == {"desk": 1, "zzz": 2}


def test_shallow_copy_shares_the_handle_and_leaves_the_original_bound(train_files: list[str]) -> None:
    pipeline: Pipeline = _nested().fit(train_files)
    clone: Pipeline = copy.copy(pipeline)
    assert clone.transform_dict({"device": "mob", "source": "a"}) == {"device": MOB_INDEX, "source": 1}
    assert clone._binding[0] is pipeline._binding[0]
    encoder = pipeline["encode"]
    assert isinstance(encoder, LabelEncoder)
    assert encoder._require_handle() is pipeline._binding[0]


class _InterleavedPipeline(Pipeline):
    """A Pipeline that calls ``hook`` before each attribute write, as _Interleaved does.

    ``hook`` is a class attribute, so copies and pickles carry none of it,
    and it is off while it runs.
    """

    hook: ClassVar[Callable[[str, Any], None] | None] = None

    @override
    def __setattr__(self, name: str, value: Any) -> None:
        cls = type(self)
        hook = cls.hook
        cls.hook = None
        try:
            if hook is not None:
                hook(name, value)
            super().__setattr__(name, value)
        finally:
            cls.hook = hook


class _RebindsAtARead(Pipeline):
    """A Pipeline whose ``at``-th read of an attribute of ``subject`` runs ``rebind`` right after the read.

    The read returns the value from before the rebind, as a read does when
    another thread fits the pipeline, or one that holds it, right after it,
    so the interleaving is forced rather than hoped for. Every attribute in
    the instance dict counts, whichever of them a bind writes. ``subject``,
    ``rebind`` and ``at`` are class attributes, and the read clears
    ``rebind`` before it runs it.
    """

    subject: ClassVar[Pipeline | None] = None
    rebind: ClassVar[Callable[[], object] | None] = None
    at: ClassVar[int] = 0

    @override
    def __getattribute__(self, name: str) -> Any:
        value: Any = super().__getattribute__(name)
        rebind = _RebindsAtARead.rebind
        if rebind is not None and self is _RebindsAtARead.subject and name in object.__getattribute__(self, "__dict__"):
            _RebindsAtARead.at -= 1
            if _RebindsAtARead.at == 0:
                _RebindsAtARead.rebind = None
                rebind()
        return value


def _two_files(tmp_path: Path) -> tuple[Path, Path]:
    """Write the file of the first fit and the file of the second.

    Args:
        tmp_path: pytest-provided temporary directory.

    Returns:
        The two paths.

    """
    first: Path = tmp_path / "first.parquet"
    second: Path = tmp_path / "second.parquet"
    pq.write_table(pa.table({"u": ["a", "b"], "v": ["p", "q"]}), first)
    pq.write_table(pa.table({"u": ["b", "c"], "v": ["q", "r"]}), second)
    return first, second


def _root_and_step(kind: type[Pipeline]) -> dict[str, Pipeline]:
    """Build a pipeline of ``kind`` that is also the step "inner" of another pipeline.

    Args:
        kind: Pipeline or a subclass of it.

    Returns:
        The pipeline as "inner" and the pipeline that holds it as "outer".

    """
    inner: Pipeline = kind([("enc", LabelEncoder(columns=["u"]))])
    return {"inner": inner, "outer": Pipeline([("inner", inner), ("other", LabelEncoder(columns=["v"]))])}


# Which of "inner" and "outer" is fitted first, and which then binds "inner"
# again. Between the two, "inner" turns from a root into a step or back.
_REBINDS: dict[str, tuple[str, str]] = {
    "root refit": ("inner", "inner"),
    "root to a step": ("inner", "outer"),
    "step to root": ("outer", "inner"),
}

_PIPELINE_RECORD: dict[str, object] = {"u": "b", "v": "q"}

# Every way to use, copy or pickle a pipeline; each answers with a record or
# the error a pipeline that is a step of another raises.
_PIPELINE_READERS: dict[str, Callable[[Pipeline], object]] = {
    "transform_dict": lambda pipeline: pipeline.transform_dict(_PIPELINE_RECORD),
    "stages_state": lambda pipeline: pipeline.stages_state(),
    "copy": lambda pipeline: copy.copy(pipeline).transform_dict(_PIPELINE_RECORD),
    "deepcopy": lambda pipeline: copy.deepcopy(pipeline).transform_dict(_PIPELINE_RECORD),
    "pickle": lambda pipeline: pickle.loads(pickle.dumps(pipeline)).transform_dict(_PIPELINE_RECORD),
}


@pytest.mark.parametrize("rebind", list(_REBINDS))
def test_a_pipeline_answers_for_the_old_fit_or_the_new_one_between_any_two_writes_of_a_bind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebind: str
) -> None:
    # REGRESSION: a bind publishes the handle and the prefix of a pipeline in
    # one assignment. They used to be separate attributes, and a pipeline
    # that turned from a root into a step of another, between two of the
    # writes, answered for the whole larger pipeline, and so did a copy or a
    # pickle taken there.
    first, second = _two_files(tmp_path)
    owners: dict[str, Pipeline] = _root_and_step(_InterleavedPipeline)
    inner: Pipeline = owners["inner"]
    owners[_REBINDS[rebind][0]].fit([first], threads=1)

    def read_all() -> list[str]:
        return [_answer(read, inner) for read in _PIPELINE_READERS.values()]

    before: list[str] = read_all()
    seen: list[list[str]] = []
    monkeypatch.setattr(_InterleavedPipeline, "hook", lambda name, value: seen.append(read_all()))
    owners[_REBINDS[rebind][1]].fit([second], threads=1)
    monkeypatch.setattr(_InterleavedPipeline, "hook", None)
    after: list[str] = read_all()
    assert seen
    for answers in seen:
        for answer, old_answer, new_answer, name in zip(answers, before, after, _PIPELINE_READERS, strict=True):
            assert old_answer != new_answer, name
            assert answer in (old_answer, new_answer), name


def _read_with_a_rebind(
    owners: dict[str, Pipeline], read: Callable[[Pipeline], object], then: str, path: Path, at: int
) -> str | None:
    """Read "inner" once, fitting ``owners[then]`` on ``path`` right after the ``at``-th read of an attribute of "inner".

    Args:
        owners: The pipeline as "inner", a _RebindsAtARead, and the pipeline
            that holds it as "outer".
        read: Uses, copies or pickles the pipeline.
        then: The owner to fit again.
        path: The file of the second fit.
        at: Which read the rebind follows.

    Returns:
        The answer as _answer gives it, or None when the read made fewer
        reads.

    """
    rebinds: list[Pipeline] = []
    _RebindsAtARead.subject = owners["inner"]
    _RebindsAtARead.at = at
    _RebindsAtARead.rebind = lambda: rebinds.append(owners[then].fit([path], threads=1))
    try:
        answer: str = _answer(read, owners["inner"])
    finally:
        _RebindsAtARead.rebind = None
        _RebindsAtARead.subject = None
    return answer if rebinds else None


# A shallow copy reads the instance dict in one step, which no read of an
# attribute precedes; the test of the writes above covers it.
@pytest.mark.parametrize("reader", [name for name in _PIPELINE_READERS if name != "copy"])
@pytest.mark.parametrize("rebind", list(_REBINDS))
def test_a_pipeline_answers_for_the_old_fit_or_the_new_one_whichever_read_a_bind_follows(
    tmp_path: Path, rebind: str, reader: str
) -> None:
    # REGRESSION: every reader of a pipeline takes the handle and the prefix
    # from one read of its binding. transform_dict, stages_state and a pickle
    # used to read them one after the other, so a bind between the reads
    # gave a pipeline that turned from a step of another into a root, or back,
    # the answers of the whole larger pipeline.
    read: Callable[[Pipeline], object] = _PIPELINE_READERS[reader]
    first_owner, then_owner = _REBINDS[rebind]
    first, second = _two_files(tmp_path)
    owners: dict[str, Pipeline] = _root_and_step(_RebindsAtARead)
    owners[first_owner].fit([first], threads=1)
    old_answer: str = _answer(read, owners["inner"])
    owners[then_owner].fit([second], threads=1)
    new_answer: str = _answer(read, owners["inner"])
    assert old_answer != new_answer
    at: int = 1
    while True:
        owners = _root_and_step(_RebindsAtARead)
        owners[first_owner].fit([first], threads=1)
        answer: str | None = _read_with_a_rebind(owners, read, then_owner, second, at)
        if answer is None:
            break
        assert answer in (old_answer, new_answer), at
        at += 1
    assert at > 1  # the reader read the pipeline at least once


class _ReadsAtItsBind(LabelEncoder):
    """A LabelEncoder that runs ``hook`` right after a pipeline binds it.

    ``hook`` is a class attribute, so a pickle carries none of it.
    """

    hook: ClassVar[Callable[[], None] | None] = None

    @override
    def _bind(self, handle: _core.FittedPipeline, stage: str, *, standalone: bool) -> None:
        super()._bind(handle, stage, standalone=standalone)
        hook = _ReadsAtItsBind.hook
        if hook is not None:
            hook()


def test_a_pipeline_reads_as_fitted_only_once_every_step_in_it_is_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A bind publishes the binding of each pipeline after it binds every step
    # in it, so a pipeline that reads as fitted has no unbound step. The
    # first use of an unpickled pipeline relies on it: a thread that finds
    # the binding published reads the steps without taking the bind lock.
    first, _ = _two_files(tmp_path)
    u_encoder: _ReadsAtItsBind = _ReadsAtItsBind(columns=["u"])
    v_encoder: _ReadsAtItsBind = _ReadsAtItsBind(columns=["v"])
    features: Pipeline = Pipeline([("u", u_encoder)])
    root: Pipeline = Pipeline([("features", features), ("v", v_encoder)])
    readers: dict[str, Callable[[], object]] = {
        "root": lambda: root.transform_dict(_PIPELINE_RECORD),
        "features": lambda: features.transform_dict(_PIPELINE_RECORD),
        "u": lambda: u_encoder.label_maps_,
        "v": lambda: v_encoder.label_maps_,
    }
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(
        _ReadsAtItsBind, "hook", lambda: seen.append({name: _outcome(read) for name, read in readers.items()})
    )
    root.fit([first], threads=1)
    unfitted: str = "RuntimeError: Pipeline is not fitted"
    # LabelEncoder numbers the sorted categories from 1.
    u_map: dict[str, dict[str, int]] = {"u": {"a": 1, "b": 2}}
    assert seen == [
        {"root": unfitted, "features": unfitted, "u": u_map, "v": "RuntimeError: _ReadsAtItsBind is not fitted"},
        {
            "root": unfitted,
            "features": "RuntimeError: Pipeline 'features' is a step of a larger pipeline; call this on the root pipeline",
            "u": u_map,
            "v": {"v": {"p": 1, "q": 2}},
        },
    ]
    assert root.transform_dict(_PIPELINE_RECORD) == {"u": 2, "v": 2}


# How long a test waits for another thread, in seconds. Each wait ends as
# soon as the thread gets where the test needs it; this only bounds a hang.
_WAIT: float = 60.0


class _WatchedLock:
    """A lock that sets an event when a thread finds it held and has to wait for it.

    Put in a pipeline's ``_bind_lock``, it tells a test that another thread
    is blocked on that lock, without timing.
    """

    def __init__(self, waited: threading.Event) -> None:
        """Make the lock, unheld.

        Args:
            waited: Set when a thread has to wait for the lock.

        """
        self._lock: threading.RLock = threading.RLock()
        self._waited: threading.Event = waited

    def acquire(self) -> None:
        """Take the lock, setting the event first when another thread holds it."""
        if not self._lock.acquire(blocking=False):
            self._waited.set()
            self._lock.acquire()

    def release(self) -> None:
        """Release the lock."""
        self._lock.release()


def test_a_thread_that_uses_an_unpickled_pipeline_while_another_binds_it_waits_for_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = _two_files(tmp_path)
    fitted: Pipeline = Pipeline([("u", _ReadsAtItsBind(columns=["u"])), ("v", LabelEncoder(columns=["v"]))])
    root: Pipeline = pickle.loads(pickle.dumps(fitted.fit([first], threads=1)))
    reached: threading.Event = threading.Event()
    vars(root)["_bind_lock"] = _WatchedLock(reached)
    answers: list[object] = []

    def read_the_last_step() -> object:
        encoder = root["v"]
        assert isinstance(encoder, LabelEncoder)
        return encoder.label_maps_

    def reader() -> None:
        answers.append(_outcome(read_the_last_step))
        reached.set()

    thread: threading.Thread = threading.Thread(target=reader)

    def start_the_reader() -> None:
        thread.start()
        assert reached.wait(_WAIT)  # the reader waits for the bind lock, or has read

    monkeypatch.setattr(_ReadsAtItsBind, "hook", start_the_reader)
    root.transform_dict(_PIPELINE_RECORD)  # the first use binds the tree, "u" first
    thread.join(_WAIT)
    assert not thread.is_alive()
    assert answers == [{"v": {"p": 1, "q": 2}}]


class _HeldFit:
    """Fits a pipeline on another thread and holds the fit in its engine call until the block ends.

    The engine call comes after the fit has read the steps. ``moved`` is set
    when the fit reaches the engine call, or when it has to wait for a
    _WatchedLock built on ``moved``. Leaving the block, or ``finish``, lets
    the engine call run and waits for the fit; when the block raised
    nothing, leaving it checks that the fit raised what it was expected to
    raise, or nothing.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        pipeline: Pipeline,
        path: Path,
        raises: type[BaseException] | None = None,
    ) -> None:
        """Prepare the fit, which ``start`` starts.

        Args:
            monkeypatch: Replaces the engine the pipeline module builds, for the test.
            pipeline: The pipeline to fit.
            path: The file to fit it on.
            raises: The exception the fit raises, or None when it returns.

        """
        self.moved: threading.Event = threading.Event()
        self._release: threading.Event = threading.Event()
        self._errors: list[BaseException] = []
        self._raises: type[BaseException] | None = raises
        self._monkeypatch: pytest.MonkeyPatch = monkeypatch
        self._thread: threading.Thread = threading.Thread(target=self._fit, args=(pipeline, path), daemon=True)

    def __enter__(self) -> Self:
        """Give the fit, not started yet.

        Returns:
            This object.

        """
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Let the engine call run and wait for the fit to return.

        Args:
            exc_type: The type of the exception that left the block, if any.
            exc: That exception.
            traceback: Its traceback.

        """
        self.finish()
        if exc_type is None:
            assert not self._thread.is_alive()
            assert [type(error) for error in self._errors] == ([] if self._raises is None else [self._raises])

    def finish(self) -> None:
        """Let the engine call run and wait for the fit to return or raise."""
        self._release.set()
        if self._thread.ident is not None:
            self._thread.join(_WAIT)

    def _fit(self, pipeline: Pipeline, path: Path) -> None:
        """Fit, keeping what it raises for the end of the block.

        Args:
            pipeline: The pipeline to fit.
            path: The file to fit it on.

        """
        try:
            pipeline.fit([path], threads=1)
        except BaseException as error:  # noqa: BLE001
            self._errors.append(error)

    def start(self) -> None:
        """Start the fit and wait until it is in the engine call or waits for a watched lock.

        The engine is replaced as the fit starts, so that fits started one
        after another each wait for their own release.
        """
        release: threading.Event = self._release

        def held_engine(threads: int, temp_dir: Any) -> SimpleNamespace:
            engine: _core.Engine = _fit_engine(threads, temp_dir)

            def fit(plan: str, paths: list[str]) -> _core.FittedPipeline:
                self.moved.set()
                assert release.wait(_WAIT)
                return engine.fit(plan, paths)

            return SimpleNamespace(fit=fit)

        self._monkeypatch.setattr("fast_feature_transform.pipeline._fit_engine", held_engine)
        self._thread.start()
        assert self.moved.wait(_WAIT)


def _scaled_file(tmp_path: Path) -> Path:
    """Write a file whose column "x" holds 0, 1 and 4.

    A MinMaxScaler fitted on it maps 4.0 exactly onto the high end of its
    feature_range: the scale is (high - low) / 4, and a division and a
    multiplication by 4 are exact.

    Args:
        tmp_path: pytest-provided temporary directory.

    Returns:
        The path.

    """
    path: Path = tmp_path / "scaled.parquet"
    pq.write_table(pa.table({"x": [0.0, 1.0, 4.0]}), path)
    return path


def _new_steps() -> list[tuple[str, Transformer]]:
    """Give the steps a test assigns: a MinMaxScaler of "x" onto (0, 10).

    Returns:
        The step list.

    """
    return [("scale", MinMaxScaler(columns=["x"], feature_range=(0, 10)))]


def _listed_stages(pipeline: Pipeline, prefix: str = "") -> list[dict[str, Any]]:
    """Give the stages_json entries that the steps a pipeline lists compile to.

    Args:
        pipeline: A pipeline.
        prefix: The dotted stage-name prefix of its steps.

    Returns:
        One entry per transformer, in execution order.

    """
    stages: list[dict[str, Any]] = []
    for name, step in pipeline.steps:
        if isinstance(step, Pipeline):
            stages.extend(_listed_stages(step, f"{prefix}{name}."))
        else:
            params: dict[str, Any] = json.loads(json.dumps(step.params()))
            stages.append({"kernel": step.kernel_id, "params": params, "stage": f"{prefix}{name}"})
    return stages


def _assert_runs_the_steps_it_lists(pipeline: Pipeline, high: float) -> None:
    """Check that a fitted pipeline runs the plan its steps describe, which scales 4.0 to ``high``.

    Args:
        pipeline: A fitted root whose one transformer is a MinMaxScaler of
            "x", fitted on _scaled_file.
        high: The high end of the feature_range the test expects.

    """
    listed: list[dict[str, Any]] = _listed_stages(pipeline)
    assert json.loads(pipeline.stages_json()) == listed  # the plan, from the fitted C++ pipeline
    assert listed[0]["params"]["feature_range"][1] == high
    assert pipeline.transform_dict({"x": 4.0}) == {"x": high}


@pytest.mark.parametrize("assigned", ["root", "nested"])
def test_steps_assigned_while_a_fit_runs_raise_and_the_fit_binds_the_steps_it_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assigned: str
) -> None:
    # REGRESSION: a fit compiles and binds one reading of the steps, and a
    # pipeline it has read refuses new steps until it returns or raises. The
    # setter used to take steps while the engine ran, and the fit bound them
    # to the plan compiled from the old ones: the pipeline listed a range of
    # (0, 10) and scaled to (0, 1).
    nested: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["x"]))])
    root: Pipeline = Pipeline([("nested", nested)])
    target: Pipeline = root if assigned == "root" else nested
    with _HeldFit(monkeypatch, root, _scaled_file(tmp_path)) as fit:
        fit.start()
        with pytest.raises(
            RuntimeError,
            match="^Pipeline is being fitted, so its steps cannot be reassigned; "
            "build a new Pipeline with the steps you want and fit that$",
        ):
            target.steps = _new_steps()
    _assert_runs_the_steps_it_lists(root, 1.0)
    with pytest.raises(RuntimeError, match="^Pipeline is already fitted"):
        target.steps = _new_steps()


def test_steps_assigned_while_a_fit_binds_the_tree_raise_and_the_fit_binds_the_steps_it_compiled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A fit ends only once it has bound every pipeline it read, so the
    # nested pipeline, assigned to after the fit binds its step and before
    # the fit publishes its binding, refuses as being fitted. A fit that ends
    # before its bind lets the nested pipeline take the steps there, and then
    # binds it to the plan compiled from the old ones.
    first, _ = _two_files(tmp_path)
    nested: Pipeline = Pipeline([("u", _ReadsAtItsBind(columns=["u"]))])
    root: Pipeline = Pipeline([("nested", nested), ("v", LabelEncoder(columns=["v"]))])
    answers: list[object] = []

    def assign() -> None:
        nested.steps = _new_steps()

    monkeypatch.setattr(_ReadsAtItsBind, "hook", lambda: answers.append(_outcome(assign)))
    root.fit([first], threads=1)
    refused: str = (
        "RuntimeError: Pipeline is being fitted, so its steps cannot be reassigned; "
        "build a new Pipeline with the steps you want and fit that"
    )
    assert answers == [refused]
    assert json.loads(root.stages_json()) == _listed_stages(root)


@pytest.mark.parametrize("failing", ["first", "second"])
def test_a_pipeline_refuses_new_steps_until_every_fit_that_read_it_has_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    # Two fits of one pipeline read its steps, one after the other, and wait
    # in their engine calls. The first or the second to read raises, on a
    # file without the column, while the other still runs, and the pipeline
    # refuses new steps until that one ends too. A pipeline that keeps a
    # flag in place of the fits that read its steps, or only the last of
    # them, takes the assignment, and then lists a range of (0, 10) and
    # scales to (0, 1).
    pipeline: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["x"]))])
    without_x: Path = tmp_path / "without_x.parquet"
    pq.write_table(pa.table({"y": [0.0]}), without_x)
    with _HeldFit(monkeypatch, pipeline, _scaled_file(tmp_path)) as running:
        with _HeldFit(monkeypatch, pipeline, without_x, raises=EngineError) as failed:
            for fit in (failed, running) if failing == "first" else (running, failed):
                fit.start()
        # The failed fit has raised, and the other waits in its engine call.
        with pytest.raises(
            RuntimeError,
            match="^Pipeline is being fitted, so its steps cannot be reassigned; "
            "build a new Pipeline with the steps you want and fit that$",
        ):
            pipeline.steps = _new_steps()
    _assert_runs_the_steps_it_lists(pipeline, 1.0)


@pytest.mark.parametrize("assigned", ["root", "nested"])
def test_a_fitted_pipeline_that_is_being_fitted_again_refuses_new_steps_as_already_fitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assigned: str
) -> None:
    # A fitted pipeline answers that it is fitted whether or not another fit
    # of it runs: its steps cannot be reassigned once that fit ends either.
    nested: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["x"]))])
    root: Pipeline = Pipeline([("nested", nested)])
    path: Path = _scaled_file(tmp_path)
    root.fit([path], threads=1)
    target: Pipeline = root if assigned == "root" else nested
    with _HeldFit(monkeypatch, root, path) as fit:
        fit.start()
        with pytest.raises(
            RuntimeError,
            match="^Pipeline is already fitted, so its steps cannot be reassigned; "
            "build a new Pipeline with the steps you want and fit that$",
        ):
            target.steps = _new_steps()
    _assert_runs_the_steps_it_lists(root, 1.0)


def test_an_assignment_raises_when_a_fit_reads_the_steps_while_it_reads_the_new_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The setter checks before it reads the new steps, and again under the
    # bind lock that a fit reads the steps under.
    pipeline: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["x"]))])
    with _HeldFit(monkeypatch, pipeline, _scaled_file(tmp_path)) as fit:

        def steps_that_start_the_fit() -> Iterator[tuple[str, Transformer]]:
            fit.start()  # the fit reads the steps and waits in the engine call
            yield from _new_steps()

        with pytest.raises(RuntimeError, match="^Pipeline is being fitted"):
            pipeline.steps = steps_that_start_the_fit()
    _assert_runs_the_steps_it_lists(pipeline, 1.0)


class _AssignsWithAHook(Pipeline):
    """A Pipeline whose steps setter runs ``hook`` right before it assigns, while it holds the bind lock.

    ``hook`` is a class attribute, cleared before it runs.
    """

    hook: ClassVar[Callable[[], None] | None] = None

    @override
    def __setattr__(self, name: str, value: Any) -> None:
        hook = _AssignsWithAHook.hook
        if name == "_steps" and hook is not None:
            _AssignsWithAHook.hook = None
            hook()
        super().__setattr__(name, value)


def test_a_fit_that_starts_while_the_setter_assigns_waits_and_runs_the_new_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline: _AssignsWithAHook = _AssignsWithAHook([("scale", MinMaxScaler(columns=["x"]))])
    with _HeldFit(monkeypatch, pipeline, _scaled_file(tmp_path)) as fit:
        vars(pipeline)["_bind_lock"] = _WatchedLock(fit.moved)
        # The fit starts once the setter has checked, and waits for the lock.
        monkeypatch.setattr(_AssignsWithAHook, "hook", fit.start)
        pipeline.steps = _new_steps()
        assert _AssignsWithAHook.hook is None  # it ran
    _assert_runs_the_steps_it_lists(pipeline, 10.0)


def test_a_fit_binds_a_nested_pipeline_after_a_first_use_of_it_that_is_still_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # REGRESSION: the first use of an unpickled pipeline loads its fit and
    # binds it under the lock of that pipeline. A fit of a pipeline that holds
    # it bound the new fit without that lock, so the loaded one could be bound
    # last: the nested pipeline and its steps then kept the old fit.
    first, second = _two_files(tmp_path)
    fitted: Pipeline = Pipeline([("u", LabelEncoder(columns=["u"]))]).fit([first], threads=1)
    nested: Pipeline = pickle.loads(pickle.dumps(fitted))
    root: Pipeline = Pipeline([("nested", nested)])
    waited: threading.Event = threading.Event()
    bind: Callable[..., None] = Transformer._bind
    with _HeldFit(monkeypatch, root, second) as fit:
        fit.start()  # it has read the steps of the nested pipeline
        vars(nested)["_bind_lock"] = _WatchedLock(waited)

        def end_the_fit() -> None:
            fit.finish()
            waited.set()

        def bind_the_loaded_fit(step: Transformer, *args: Any, **kwargs: Any) -> None:
            monkeypatch.setattr(Transformer, "_bind", bind)
            threading.Thread(target=end_the_fit, daemon=True).start()
            assert waited.wait(_WAIT)  # the fit waits for the lock, or has ended
            bind(step, *args, **kwargs)

        monkeypatch.setattr(Transformer, "_bind", bind_the_loaded_fit)
        nested._ensure_bound()
    encoder = nested["u"]
    assert isinstance(encoder, LabelEncoder)
    assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}
    with pytest.raises(RuntimeError, match="is a step of a larger pipeline"):
        nested.transform_dict({"u": "b"})


@pytest.mark.parametrize("at", [1, 2])
def test_a_first_use_that_is_binding_a_step_does_not_replace_a_fit_of_it_that_ends_meanwhile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: int
) -> None:
    # REGRESSION: the first use of an unpickled pipeline read the fit of a step
    # to compare it with its own, and then stored its own. A fit of the step on
    # another thread could end in between, and the older one replaced it.
    first, second = _two_files(tmp_path)
    encoder: _RefittedLabelEncoder = _RefittedLabelEncoder(columns=["u"])
    one, two = (Pipeline([("u", encoder)]).fit([first], threads=1) for _ in range(2))
    one, two, encoder = pickle.loads(pickle.dumps((one, two, encoder)))
    assert one.transform_dict({"u": "b"}) == {"u": 2}  # the step has a fit to compare with
    monkeypatch.setattr(_RefitsAtARead, "at", at)
    monkeypatch.setattr(_RefitsAtARead, "refit", lambda: encoder.fit([second], threads=1))
    assert two.transform_dict({"u": "b"}) == {"u": 2}
    assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}
    assert encoder.transform_dict({"u": "b"}) == {"u": 1}


@pytest.mark.parametrize("at", [1, 2])
@pytest.mark.parametrize("read", ["label_maps_", "vocab_size"])
def test_a_step_of_an_unpickled_pipeline_stays_fitted_while_a_newer_fit_of_it_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: str, at: int
) -> None:
    # The fit of an unpickled pipeline and a newer one have an attribute each.
    # A fit that ends while another thread reads them sets one and clears the
    # other, and the reader finds the old fit or the new one, never neither.
    first, second = _two_files(tmp_path)
    fitted: Pipeline = Pipeline([("u", _RefittedLabelEncoder(columns=["u"]))]).fit([first], threads=1)
    encoder = pickle.loads(pickle.dumps(fitted))["u"]
    monkeypatch.setattr(_RefitsAtARead, "at", at)
    monkeypatch.setattr(_RefitsAtARead, "refit", lambda: encoder.fit([second], threads=1))
    if read == "vocab_size":
        assert encoder.vocab_size("u") == 3  # in both fits
    else:
        assert encoder.label_maps_ in ({"u": {"a": 1, "b": 2}}, {"u": {"b": 1, "c": 2}})
    assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}
    assert encoder._unpickled_binding is None  # so the old fit is freed


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
def test_a_step_keeps_the_fit_of_its_own_that_it_is_pickled_with(tmp_path: Path, how: str, nested: bool) -> None:
    # REGRESSION: a step that is fitted on its own after its pipeline has the
    # newer fit, and a pickle or a deep copy of both holds the two fits. The
    # first use of the restored pipeline put its older fit on the step, which
    # then raised that it was a step of a larger pipeline.
    first, second = _two_files(tmp_path)
    encoder: LabelEncoder = LabelEncoder(columns=["u"])
    step: LabelEncoder | Pipeline = Pipeline([("u", encoder)]) if nested else encoder
    root: Pipeline = Pipeline([("step", step)]).fit([first], threads=1)
    step.fit([second], threads=1)
    tree: tuple[Pipeline, LabelEncoder | Pipeline, LabelEncoder] = (root, step, encoder)
    root, step, encoder = copy.deepcopy(tree) if how == "deepcopy" else pickle.loads(pickle.dumps(tree))
    for _ in range(2):  # the first use, and a later one
        assert root.transform_dict({"u": "b"}) == {"u": 2}
        assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}
        assert step.transform_dict({"u": "b"}) == {"u": 1}


@pytest.mark.parametrize("nested_first", [False, True])
@pytest.mark.parametrize("used_first", ["root", "nested"])
@pytest.mark.parametrize("refitted", ["before the pickle", "after the pickle"])
def test_a_step_that_a_pickle_shares_with_a_refitted_nested_pipeline_gets_both_fits(
    tmp_path: Path, nested_first: bool, used_first: str, refitted: str
) -> None:
    # REGRESSION: a pickle of 0.0.4 holds one object for a step that is in a
    # nested pipeline and beside it. The nested pipeline here is fitted again
    # after the whole one. Each place reports the fit that it runs with,
    # whichever pipeline is used first.
    paths: list[Path] = [tmp_path / f"{number}.parquet" for number in range(2)]
    for number, path in enumerate(paths):
        pq.write_table(pa.table({"x": [10.0 * number, 10.0 * number + 2.0]}), path)
    scaler: StandardScaler = StandardScaler(["x"], with_mean=False)
    nested: Pipeline = Pipeline([("scale", scaler)])
    steps: list[tuple[str, Transformer | Pipeline]] = [("nested", nested), ("beside", scaler)]
    root: Pipeline = Pipeline(steps if nested_first else steps[::-1]).fit([paths[0]], threads=1)
    if refitted == "before the pickle":
        nested.fit([paths[1]], threads=1)
    nested._steps = [("scale", root["beside"])]
    root, nested = pickle.loads(pickle.dumps((root, nested)))
    if refitted == "after the pickle":
        nested.fit([paths[1]], threads=1)
    for pipeline in (root, nested) if used_first == "root" else (nested, root):
        assert pipeline.transform_dict({"x": 0.0}) == {"x": 0.0}
    assert root["nested"] is nested
    assert root["beside"].mean_ == {"x": 1.0}
    assert nested["scale"].mean_ == {"x": 11.0}
    assert json.loads(nested.stages_state())["scale"]["means"] == {"x": 11.0}


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("alone", [False, True])
def test_the_first_use_of_an_unpickled_pipeline_leaves_a_newer_fit_of_its_step(
    tmp_path: Path, nested: bool, alone: bool
) -> None:
    # REGRESSION: a step unpickled together with its pipeline can be fitted
    # again, on its own or in another pipeline, before the pipeline is used.
    # That first use loads the fit the pipeline was pickled with and binds
    # its steps. It put the older fit over the newer one, and a step fitted
    # on its own then raised that it was a step of a larger pipeline.
    first, second = _two_files(tmp_path)
    encoder: LabelEncoder = LabelEncoder(columns=["u"])
    step: LabelEncoder | Pipeline = Pipeline([("u", encoder)]) if nested else encoder
    root: Pipeline = Pipeline([("step", step)]).fit([first], threads=1)
    root, step, encoder = pickle.loads(pickle.dumps((root, step, encoder)))
    fitted: LabelEncoder | Pipeline = step if alone else Pipeline([("other", step)])
    fitted.fit([second], threads=1)
    assert root.transform_dict({"u": "b"}) == {"u": 2}
    assert fitted.transform_dict({"u": "b"}) == {"u": 1}
    assert encoder.label_maps_ == {"u": {"b": 1, "c": 2}}
    if nested and not alone:
        with pytest.raises(RuntimeError, match="^Pipeline 'other' is a step of a larger pipeline"):
            step.transform_dict({"u": "b"})


def test_overlapping_fits_of_a_repeated_step_leave_the_steps_of_the_one_that_ends_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # REGRESSION: a fit gives the second occurrence of a step a copy. Here the
    # last fit reads the copy of the fit before it, so it makes none, and the
    # first fit ends in between and stores a copy of its own. The pipeline
    # kept that copy, which reported the first fit while the pipeline ran the
    # last one.
    paths: list[Path] = [tmp_path / f"{number}.parquet" for number in range(3)]
    for number, path in enumerate(paths):
        pq.write_table(pa.table({"x": [10.0 * number, 10.0 * number + 2.0]}), path)
    scaler: StandardScaler = StandardScaler(["x"], with_mean=False)
    pipeline: Pipeline = Pipeline([("first", scaler), ("second", scaler)])
    with _HeldFit(monkeypatch, pipeline, paths[0]) as longest:
        longest.start()
        with _HeldFit(monkeypatch, pipeline, paths[1]) as fit:
            fit.start()
        with _HeldFit(monkeypatch, pipeline, paths[2]) as last:
            last.start()
            longest.finish()
    runs: dict[str, Any] = json.loads(pipeline.stages_state())
    for name, step in pipeline.steps:
        assert isinstance(step, StandardScaler)
        assert step.mean_ == runs[name]["means"] == {"x": 21.0}


class _UnreadableScaler(MinMaxScaler):
    """A MinMaxScaler whose parameters raise ValueError when a fit reads them."""

    @override
    def params(self) -> dict[str, Any]:
        raise ValueError("the parameters cannot be read")


@pytest.mark.parametrize("failure", ["read", "engine", "threads"])
def test_a_fit_that_raises_leaves_every_pipeline_in_its_tree_taking_new_steps(tmp_path: Path, failure: str) -> None:
    nested: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["missing"]))])
    # The tree lists the nested pipeline twice, and the fit reads it once.
    steps: list[tuple[str, Transformer | Pipeline]] = [("nested", nested), ("again", nested)]
    if failure == "read":
        steps.append(("last", _UnreadableScaler(columns=["x"])))
    root: Pipeline = Pipeline(steps)
    path: Path = _scaled_file(tmp_path)
    if failure == "read":
        with pytest.raises(ValueError, match="^the parameters cannot be read$"):
            root.fit([path], threads=1)  # raised after the fit has read both pipelines
    elif failure == "engine":
        with pytest.raises(EngineError, match="missing"):
            root.fit([path], threads=1)
    else:
        with pytest.raises(ValueError, match="^threads must be"):
            root.fit([path], threads=-1)  # refused after the fit has read the steps
    nested.steps = _new_steps()
    root.steps = [("nested", nested)]
    root.fit([path], threads=1)
    _assert_runs_the_steps_it_lists(root, 10.0)


def test_a_pipeline_keeps_the_fits_that_ended_only_until_a_fit_reads_it_again(tmp_path: Path) -> None:
    # A fit ends without taking a lock, and each fit that reads the steps
    # drops the fits that have ended: a pipeline fitted and failed again and
    # again keeps one ended fit, not one for every fit.
    nested: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["missing"]))])
    root: Pipeline = Pipeline([("nested", nested)])
    path: Path = _scaled_file(tmp_path)
    for _ in range(3):
        with pytest.raises(EngineError, match="missing"):
            root.fit([path], threads=1)
    assert [fit.running for fit in root._fits] == [False]
    assert [fit.running for fit in nested._fits] == [False]


# Each instruction that a call runs in Pipeline.fit and in the functions that
# take a pipeline's lock or bind its steps gets a KeyboardInterrupt in turn.
# The call is a fit that raises EngineError (a missing column), one that
# returns, or the first use of an unpickled pipeline, each of a new tree of
# two pipelines. An INSTRUCTION callback of sys.monitoring marks a SIGINT
# pending right before the instruction: interrupt_main runs inside a for
# loop's own iteration, where the interpreter does not check for a signal,
# and the loop ends without a backward jump, which would. The interrupt then
# lands where the interpreter next checks, as a SIGINT that arrives at that
# instruction does, and never in the callback. A pending interrupt lands, at
# the latest, in a call the child makes once the call has returned or raised.
# The child prints, for each instruction, the function it is in, whether the
# interrupt landed in the call or after it, and what the root and the nested
# pipeline do then: an assignment of new steps after a fit, and an answer for
# a record after a first use.
_INTERRUPTED_CHILD: str = """
import _thread
import json
import pickle
import signal
import sys

from fast_feature_transform import MinMaxScaler, Pipeline
from fast_feature_transform.pipeline import _holding
from fast_feature_transform.transformers import Transformer

path = sys.argv[1]
signal.signal(signal.SIGINT, signal.default_int_handler)
monitoring = sys.monitoring
tool = monitoring.DEBUGGER_ID
monitoring.use_tool_id(tool, "interrupts")
functions = [Pipeline.fit, Pipeline._to_tree, Pipeline._adopt, Pipeline._bind_stages, Pipeline._ensure_bound]
functions += [Transformer._bind, _holding]
codes = {}
for function in functions:
    code = function.__code__
    for inner in (code, *(constant for constant in code.co_consts if isinstance(constant, type(code)))):
        codes[inner] = function.__name__


def watch(events):
    for code in codes:
        monitoring.set_local_events(tool, code, events)


def set_an_interrupt_pending():
    for _ in iter(_thread.interrupt_main, None):
        pass


def interrupt_lands_here():
    pass


def take_new_steps(pipeline):
    try:
        pipeline.steps = [("scale", MinMaxScaler(columns=["x"]))]
    except RuntimeError as error:
        return str(error).partition(",")[0]
    return "takes new steps"


def answer_a_record(pipeline):
    try:
        return pipeline.transform_dict({"x": 4.0})
    except RuntimeError as error:
        return str(error).partition(";")[0]


def new_tree(column):
    nested = Pipeline([("scale", MinMaxScaler(columns=[column]))])
    return Pipeline([("nested", nested), ("last", MinMaxScaler(columns=["x"]))])


def run(kind, number):
    root = pickle.loads(fitted) if kind == "first use" else new_tree(kind)
    nested = root._steps[0][1]
    ran = []

    def before(executing, at):
        ran.append(codes[executing])
        if len(ran) == number:
            watch(0)
            set_an_interrupt_pending()

    monitoring.register_callback(tool, monitoring.events.INSTRUCTION, before)
    watch(monitoring.events.INSTRUCTION)
    landed = None
    try:
        try:
            if kind == "first use":
                root.transform_dict({"x": 4.0})
            else:
                root.fit([path], threads=1)
        except KeyboardInterrupt:
            landed = "in the call"
        except Exception:
            pass
        interrupt_lands_here()
    except KeyboardInterrupt:
        landed = "after the call"
    watch(0)
    if root._bind_lock.locked() or nested._bind_lock.locked():
        return ran, landed, ["a lock is held"]
    check = answer_a_record if kind == "first use" else take_new_steps
    return ran, landed, [check(root), check(nested)]


fitted = pickle.dumps(new_tree("x").fit([path], threads=1))
results = {}
for kind in ("missing", "x", "first use"):
    results[kind] = []
    for number in range(1, len(run(kind, None)[0]) + 1):
        ran, landed, then = run(kind, number)
        results[kind].append([ran[-1], landed, then])
print(json.dumps(results))
"""


def test_an_interrupt_at_each_instruction_that_takes_a_lock_or_binds_leaves_every_pipeline_usable(
    tmp_path: Path,
) -> None:
    # REGRESSION: a KeyboardInterrupt that arrives at any instruction of a fit
    # or a first use leaves no lock held, and each pipeline of the tree
    # fitted, or taking new steps. An interrupt that landed right after
    # "with lock" had taken the lock left it held for good, and the next fit
    # or first use waited forever. A fit also used to give a count back to
    # each pipeline it had read as it returned or raised, and an interrupt
    # there left a pipeline refusing new steps as being fitted.
    command: list[str] = [sys.executable, "-c", _INTERRUPTED_CHILD, str(_scaled_file(tmp_path))]
    child = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, timeout=120, check=False)  # nosec B603
    assert child.returncode == 0, child.stderr
    results: dict[str, list[list[Any]]] = json.loads(child.stdout)
    unfitted: list[str] = ["takes new steps", "takes new steps"]
    fitted: list[str] = ["Pipeline is already fitted", "Pipeline is already fitted"]
    # A bind that is interrupted can have bound the nested pipeline only.
    half: list[str] = ["takes new steps", "Pipeline is already fitted"]
    assert [row for row in results["missing"] if row[1] is None or row[2] != unfitted] == []
    assert [row for row in results["x"] if row[1] is None or row[2] not in (unfitted, half, fitted)] == []
    assert [row for row in results["x"] if row[0] == "fit" and row[2] == half] == []
    assert {tuple(row[2]) for row in results["x"]} == {tuple(unfitted), tuple(half), tuple(fitted)}
    # The next use loads the fit that an interrupted first use did not bind.
    used: list[Any] = [{"x": 1.0}, "Pipeline 'nested' is a step of a larger pipeline"]
    assert [row for row in results["first use"] if row[1] is None or row[2] != used] == []
    # Each function ran, and the interrupts landed both in the fit and after it.
    assert {row[0] for row in results["x"]} == {"fit", "_to_tree", "_adopt", "_bind_stages", "_bind", "_holding"}
    assert {row[0] for row in results["first use"]} == {"_ensure_bound", "_bind_stages", "_bind", "_holding"}
    for kind in ("missing", "x"):
        assert {row[1] for row in results[kind]} == {"in the call", "after the call"}


_DUPLICATES: dict[str, Callable[[Pipeline], Pipeline]] = {
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda pipeline: pickle.loads(pickle.dumps(pipeline)),
}


@pytest.mark.parametrize("duplicate", list(_DUPLICATES))
def test_a_copy_taken_while_a_fit_runs_takes_new_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duplicate: str
) -> None:
    pipeline: Pipeline = Pipeline([("scale", MinMaxScaler(columns=["x"]))])
    path: Path = _scaled_file(tmp_path)
    with _HeldFit(monkeypatch, pipeline, path) as fit:
        fit.start()
        clone: Pipeline = _DUPLICATES[duplicate](pipeline)
        clone.steps = _new_steps()
    _assert_runs_the_steps_it_lists(pipeline, 1.0)
    clone.fit([path], threads=1)
    _assert_runs_the_steps_it_lists(clone, 10.0)


def test_numpy_integers_are_accepted_for_counts_and_threads(train_files: list[str]) -> None:
    count: Any = np.int64(2)
    threads: Any = np.int32(1)
    encoder: LabelEncoder = LabelEncoder(columns=["device"], min_count=count).fit(train_files, threads=threads)
    assert encoder.min_count == 2
    assert encoder.label_maps_["device"] == {"mob": 1}


def test_number_options_given_as_numpy_numbers_fit_and_answer_like_plain_ones(train_files: list[str]) -> None:
    count: Any = np.int64(2)
    fill: Any = np.int8(-1)
    share: Any = np.float32(0.5)
    leaf: Any = np.uint8(1)
    smoothing: Any = np.float16(0.5)
    feature_range: Any = (np.int64(-1), np.float32(2))
    pairs: list[tuple[Transformer, Transformer]] = [
        (
            CountEncoder(columns=["device"], min_group_size=count, handle_unknown=fill),
            CountEncoder(columns=["device"], min_group_size=2, handle_unknown=-1),
        ),
        (
            CountEncoder(columns=["device"], min_group_size=share),
            CountEncoder(columns=["device"], min_group_size=0.5),
        ),
        (
            TargetEncoder(target="price", columns=["device"], min_samples_leaf=leaf, smoothing=smoothing),
            TargetEncoder(target="price", columns=["device"], min_samples_leaf=1, smoothing=0.5),
        ),
        (
            MinMaxScaler(columns=["price"], feature_range=feature_range),
            MinMaxScaler(columns=["price"], feature_range=(-1.0, 2.0)),
        ),
    ]
    records: list[dict[str, Any]] = [{"device": "tab", "price": 2.0}, {"device": "never seen", "price": 9.0}]
    answers: list[list[dict[str, Any]]] = []
    for given, plain in pairs:
        given.fit(train_files)
        plain.fit(train_files)
        assert json.dumps(given.params()) == json.dumps(plain.params())
        answers.append([given.transform_dict(dict(record)) for record in records])
        assert repr(answers[-1]) == repr([plain.transform_dict(dict(record)) for record in records])
    # The count 2 and the share 0.5 of the four rows are the same threshold,
    # so desk and tab, seen once each, fold into one group of 2. An unseen
    # category gets the fill -1, or 0 by default.
    assert [answer["device"] for answer in answers[0]] == [2, -1]
    assert [answer["device"] for answer in answers[1]] == [2, 0]


def test_fitted_state_is_read_once_per_binding(train_files: list[str]) -> None:
    encoder: LabelEncoder = LabelEncoder(columns=["device"]).fit(train_files)
    first = encoder.label_maps_
    cached = encoder._state()
    assert encoder.label_maps_ == first
    assert encoder._state() is cached
    assert encoder.vocab_size("device") == len(first["device"]) + 1
    encoder.fit(train_files)  # a new binding invalidates the cached view
    assert encoder._state() is not cached
    assert encoder.label_maps_ == first


@pytest.mark.parametrize("transformer", _FITTED_TRANSFORMERS)
def test_editing_a_fitted_table_leaves_the_next_read_unchanged(tmp_path: Path, transformer: type[Transformer]) -> None:
    # REGRESSION: both levels of a fitted table belong to the caller.
    # Clearing the returned dict or one column of it used to change the
    # next read, even though the fitted pipeline went on using the old values.
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"c": ["a", "b", "a", "b"], "x": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 1, 0]}), path)
    step = transformer(**_refit_arguments(transformer)).fit([path])
    for name, read in _fitted_readers(transformer).items():
        if name.startswith("vocab_size("):
            continue
        result = read(step)
        if isinstance(result, (dict, list)):
            expected = copy.deepcopy(result)
            if isinstance(result, dict):
                for column in result.values():
                    if isinstance(column, (dict, list)):
                        column.clear()
                assert read(step) == expected, name
            result.clear()
            assert read(step) == expected, name


@pytest.mark.parametrize("nested", [False, True])
def test_repeated_steps_keep_their_own_fitted_state(tmp_path: Path, nested: bool) -> None:
    # REGRESSION: the first scaler sees the raw values and the second
    # sees the centered ones. Both used to report the second mean until
    # a save and load rebuilt the tree with a separate object per step.
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": [10.0, 20.0]}), path)
    scaler = StandardScaler(["x"])
    step = Pipeline([("scale", scaler)]) if nested else scaler
    root = Pipeline([("first", step), ("second", step)]).fit([path])
    assert root["first"] is step
    assert root["second"] is not step
    root.save(tmp_path / "saved")
    # A pickle of 0.0.4 holds one object for both steps.
    again = StandardScaler(["x"])
    shared = Pipeline([("scale", again)]) if nested else again
    old = Pipeline.__new__(Pipeline)
    old.__setstate__({**root.__getstate__(), "steps": [("first", shared), ("second", shared)]})
    for pipe in (root, old, pickle.loads(pickle.dumps(root)), Pipeline.load(tmp_path / "saved")):
        for name, expected in (("first", 15.0), ("second", 0.0)):
            item = pipe[name]
            fitted = item["scale"] if isinstance(item, Pipeline) else item
            assert isinstance(fitted, StandardScaler)
            assert fitted.mean_ == {"x": expected}
        assert pipe.transform_dict({"x": 20.0}) == {"x": 1.0}


def test_unpickling_repeated_steps_at_two_levels_gives_each_its_own_binding(tmp_path: Path) -> None:
    # REGRESSION: the second copy of the scaler in the first pipeline
    # belongs to that pipeline. A pickle can repeat both the pipeline and
    # its scaler. Binding the first pipeline then leaves a new scaler in
    # the list that the second pipeline copies.
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": [10.0, 20.0]}), path)
    scaler = StandardScaler(["x"])
    pair = Pipeline([("a", scaler), ("b", scaler)])
    root = Pipeline([("first", pair), ("second", pair)]).fit([path])

    # Restore the shared objects that an older pickle held at both levels.
    loaded = StandardScaler(["x"])
    shared = Pipeline([("a", loaded), ("b", loaded)])
    restored = Pipeline.__new__(Pipeline)
    restored.__setstate__({**root.__getstate__(), "steps": [("first", shared), ("second", shared)]})
    first, second = restored["first"], restored["second"]
    assert isinstance(first, Pipeline)
    assert isinstance(second, Pipeline)
    steps = [step for _, step in first.steps + second.steps]
    assert len({id(step) for step in steps}) == 4
    assert [vars(step)["_unpickled_binding"][1] for step in steps] == ["first.a", "first.b", "second.a", "second.b"]
