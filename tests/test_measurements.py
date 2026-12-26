"""Автономные проверки D09. Все показания и операции искусственные."""

import ctypes
import runpy
import sys
import threading
import weakref
from ctypes import wintypes
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from clip_lab.experiments import measurements as m

CPU = m.Policy("image_batch", "attempt-1", "conditions-1", 32, None, 1)
GPU = replace(CPU, cuda_index=2)


@pytest.mark.parametrize(
    "change",
    [
        dict(batch_size=True),
        dict(batch_size=0),
        dict(batch_size=129),
        dict(number=False),
        dict(number=0),
        dict(number=11),
        dict(cuda_index=False),
        dict(cuda_index=-1),
        dict(conditions=" "),
        dict(attempt=None),
        dict(operation="other"),
        dict(phase="calibration"),
        dict(phase="warmup", number=6),
        dict(operation="gallery_build", phase="warmup"),
        dict(operation="gallery_build", number=4),
    ],
)
def test_invalid_policy(change):
    with pytest.raises(ValueError):
        replace(CPU, **change)


def test_passive_import_and_cpu_without_torch(monkeypatch):
    forbid = Mock(side_effect=AssertionError("Обращение при импорте"))
    monkeypatch.setitem(sys.modules, "torch", None)
    with monkeypatch.context() as patch:
        patch.setattr(ctypes, "WinDLL", forbid, raising=False)
        patch.setattr(threading.Thread, "start", forbid)
        runpy.run_path(m.__file__)
    forbid.assert_not_called()
    assert run_once().repeat.vram == m.Vram()


def test_unsupported_platform(monkeypatch):
    monkeypatch.setattr(m.sys, "platform", "unsupported")
    action = Mock()
    with pytest.raises(OSError, match="Windows x64") as exc:
        m.measure(action, None, CPU)
    action.assert_not_called()
    assert m.failure_of(exc.value).issues[0].stage == "prepare"


@pytest.mark.skipif(sys.platform != "win32", reason="ABI Windows x64")
def test_windows_abi_and_last_error(monkeypatch):
    counters = m._Counters
    assert ctypes.sizeof(counters) == 80 and ctypes.alignment(counters) == 8
    assert [getattr(counters, name).offset for name, _ in counters._fields_] == [
        0,
        4,
        8,
        16,
        24,
        32,
        40,
        48,
        56,
        64,
        72,
    ]
    handle = 2**64 - 1
    current = Mock(return_value=handle)

    def read(process, pointer, size):
        data = ctypes.cast(pointer, ctypes.POINTER(counters)).contents
        assert process == handle and size == data.cb == 80
        data.PeakWorkingSetSize = 2**39
        data.WorkingSetSize = 2**35 + 17
        data.PrivateUsage = 2**36
        return 1

    info = Mock(side_effect=read)
    libraries = {
        "kernel32": SimpleNamespace(GetCurrentProcess=current),
        "psapi": SimpleNamespace(GetProcessMemoryInfo=info),
    }

    def library(name, *, use_last_error):
        assert use_last_error is True
        return libraries[name]

    monkeypatch.setattr(ctypes, "WinDLL", library)
    counter = m.WorkingSet()
    assert counter() == 2**35 + 17
    assert current.argtypes == [] and current.restype is wintypes.HANDLE
    assert info.restype is wintypes.BOOL
    assert info.argtypes == [wintypes.HANDLE, ctypes.POINTER(counters), wintypes.DWORD]
    info.side_effect = None
    info.return_value = 0
    last_error = Mock(side_effect=[5])
    monkeypatch.setattr(ctypes, "get_last_error", last_error)
    with pytest.raises(OSError) as exc:
        counter()
    assert exc.value.winerror == 5
    last_error.assert_called_once_with()


@pytest.mark.parametrize(
    "values",
    [
        (11, 10, 15, 20),
        (5, 6, 21, 20),
        (5, 6, 4, 20),
        (5, 12, 6, 10),
        (True, 6, 7, 8),
        (1, 2, 3, 4.0),
        (-1, 2, 3, 4),
        (1, None, 3, 4),
    ],
)
def test_invalid_vram(values):
    with pytest.raises(ValueError, match="VRAM"):
        m.Vram(*values).check(0)


def workers():
    return [t for t in threading.enumerate() if t.name == "clip-lab-ram"]


@pytest.fixture(autouse=True)
def no_leaks():
    assert not workers()
    yield
    assert not workers()
    assert not m.MEASUREMENT_WINDOW.locked()


def fake_clock(times=(99, 100, 200, 201)):
    main = threading.current_thread()
    ticks = Mock(side_effect=times)
    return lambda: ticks() if threading.current_thread() is main else 100


def fake_cuda():
    cuda = Mock(spec=m.Cuda)
    cuda.memory_allocated.return_value = 10
    cuda.memory_reserved.return_value = 15
    cuda.max_memory_allocated.return_value = 20
    cuda.max_memory_reserved.return_value = 30
    return cuda


def run_once(
    policy=CPU, *, action=lambda x: x, times=(99, 100, 200, 201), values=(20, 30), cuda=None
):
    return m.measure(
        action, "input", policy, clock=fake_clock(times), ram=Mock(side_effect=values), cuda=cuda
    )


@pytest.mark.parametrize("policy", [CPU, GPU])
def test_order_and_result(monkeypatch, policy):
    trace = []
    times = iter((99, 100, 200, 201))
    main = threading.current_thread()

    def clock():
        if threading.current_thread() is not main:
            return 100
        value = next(times)
        trace.append(value)
        return value

    def record(name, value=None):
        def read(device):
            assert device == 2
            if name.startswith("max"):
                assert not workers()
            trace.append(name)
            return value

        return read

    cuda = fake_cuda()
    before = ["synchronize", "reset_peak_memory_stats", "memory_allocated", "memory_reserved"]
    after = ["max_memory_allocated", "max_memory_reserved"]
    for name in before + after:
        method = getattr(cuda, name)
        method.side_effect = record(name, method.return_value)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def action(inputs):
        assert len(workers()) == 1
        trace.append("action")
        return inputs + 1

    def ram():
        trace.append("ram")
        return 2**35

    out = m.measure(action, 9, policy, clock=clock, ram=ram)
    assert out.result == 10
    row = out.repeat.row()
    assert row["speed"] == 320_000_000 and row["duration_ns"] == 100
    assert row["ram_boundaries_only"] and row["ram_intervals_ns"] == [102]
    assert row["ram_largest_gap_ns"] == 102 and row["ram_internal_count"] == 0
    assert row["ram_delta"] == 0 and row["ram_max_observed"] == 2**35
    start = ["ram", 99, 100, "action"]
    end = [200, "ram", 201]
    if policy is GPU:
        assert trace == before + start + ["synchronize"] + end + after
        assert out.repeat.vram == m.Vram(10, 15, 20, 30)
    else:
        assert trace == start + end and not cuda.mock_calls
        assert out.repeat.vram == m.Vram()


def test_exclusive_window_and_release_previous_output():
    class Tensor:
        pass

    def operation(_):
        with pytest.raises(RuntimeError, match="занято"):
            run_once(GPU, cuda=fake_cuda())
        return Tensor()

    first = run_once(action=operation)
    previous = weakref.ref(first.result)
    saved = first.repeat
    del first
    assert previous() is None and not workers()
    second = run_once(replace(CPU, number=2), action=operation)
    assert saved.policy.number == 1 and second.repeat.policy.number == 2


@pytest.mark.parametrize("values, delta", [((90, 20), 0), ((30, 90), 60)])
def test_boundary_maximum(values, delta):
    row = run_once(times=(100, 100, 200, 200), values=values).repeat.row()
    assert row["ram_max_observed"] == 90 and row["ram_delta"] == delta
    assert row["ram_intervals_ns"] == [100]


@pytest.mark.parametrize(
    "times",
    [
        (99, 100, 100, 101),
        (99, 100, 98, 101),
        (101, 100, 200, 201),
        (99, 100, 200, 199),
        (99, True, 200, 201),
        (99, 100, 200.0, 201),
    ],
)
def test_invalid_times(times):
    with pytest.raises(ValueError) as exc:
        run_once(times=times)
    row = m.failure_of(exc.value).partial.row()
    assert row["status"] == "failed" and row["speed"] is None


def test_skip_overdue_deadlines_and_irregular_intervals():
    assert m._next_deadline(100, 35_000_100) == 40_000_100
    assert m._next_deadline(100, 40_000_100) == 50_000_100
    main = threading.current_thread()
    finished = threading.Event()
    ticks = iter((35_000_100, 36_000_100, 40_000_100, 42_000_100))
    times = iter((95, 100, 50_000_100, 50_000_120))
    values = iter((11, 99, 40, 20))

    def clock():
        if threading.current_thread() is main:
            return next(times)
        tick = next(ticks, 42_000_100)
        if tick == 42_000_100:
            finished.set()
        return tick

    def operation(_):
        assert finished.wait(5)

    row = m.measure(operation, None, CPU, clock=clock, ram=values.__next__).repeat.row()
    assert row["ram_samples"] == [
        dict(offset_ns=-5, kind="baseline", bytes=11),
        dict(offset_ns=36_000_000, kind="internal", bytes=99),
        dict(offset_ns=42_000_000, kind="internal", bytes=40),
        dict(offset_ns=50_000_020, kind="final", bytes=20),
    ]
    assert row["ram_intervals_ns"] == [36_000_005, 6_000_000, 8_000_020]
    assert row["ram_largest_gap_ns"] == 36_000_005
    assert row["ram_internal_count"] == 2 and not row["ram_boundaries_only"]
    assert row["ram_max_observed"] == 99 and row["ram_delta"] == 88


@pytest.mark.parametrize("late", [0, 10])
def test_read_straddles_end(late):
    main = threading.current_thread()
    reading, release = threading.Event(), threading.Event()
    times = iter((90, 100, 20_000_100, 20_000_120))
    ticks = iter((10_000_100, 20_000_100 + late))

    def clock():
        if threading.current_thread() is main:
            return next(times)
        return next(ticks, 20_000_100 + late)

    def ram():
        if threading.current_thread() is not main:
            reading.set()
            assert release.wait(5)
            return 999
        if reading.is_set():
            release.set()
        return 10

    def operation(_):
        assert reading.wait(5)

    out = m.measure(operation, None, CPU, clock=clock, ram=ram)
    assert release.is_set() and not workers()
    row = out.repeat.row()
    assert row["ram_boundaries_only"] and row["ram_max_observed"] == 10
    assert row["ram_internal_count"] == 0


def test_endpoints_excluded_from_internal_samples():
    sampler = m._Sampler(fake_clock(), lambda: 10)
    sampler.t0, sampler.t1 = 100, 200
    sampler.baseline = m._Reading("baseline", 100, 10)
    sampler.final = m._Reading("final", 200, 15)
    sampler.internal = [m._Reading("internal", t, 999) for t in (100, 200)]
    row = sampler.snapshot(CPU, m.Vram(), None).row()
    assert row["ram_internal_count"] == 0 and row["ram_max_observed"] == 15


def windows_error():
    error = OSError("PSAPI")
    error.winerror = 5
    return error


@pytest.mark.parametrize("stage", ["baseline", "final"])
def test_failed_boundary(stage):
    action = Mock()
    error = windows_error()
    with pytest.raises(OSError) as exc:
        run_once(action=action, values=[error] if stage == "baseline" else [25, error])
    assert exc.value is error
    failure = m.failure_of(error)
    assert failure.issues[0].stage == stage
    row = failure.partial.row()
    assert row["status"] == "failed" and row["speed"] is None
    assert row["ram_final"] is None and row["ram_boundaries_only"] is None
    if stage == "baseline":
        action.assert_not_called()
        assert failure.partial.t0 is None and failure.issues[0].error.winerror == 5
        assert row["ram_samples"] == row["ram_errors"] == []
        assert row["ram_max_observed"] is row["ram_delta"] is None
    else:
        action.assert_called_once_with("input")
        assert row["ram_baseline"] == row["ram_max_observed"] == 25
        assert row["ram_delta"] == 0
        assert row["ram_errors"] == [dict(offset_ns=101, kind="final", code=5)]


@pytest.mark.parametrize("stage", ["internal", "worker"])
def test_worker_failure_is_propagated(stage):
    from clip_lab.artifacts.runs import classify_error

    main = threading.current_thread()
    error = windows_error() if stage == "internal" else RuntimeError("часы")
    ticks = iter((99, 100, 25_000_100, 25_000_101))
    failed = threading.Event()

    def clock():
        if threading.current_thread() is main:
            return next(ticks)
        if stage == "worker":
            failed.set()
            raise error
        return 10_000_100

    def ram():
        if threading.current_thread() is not main:
            failed.set()
            raise error
        return 42

    def action(_):
        assert failed.wait(5)

    with pytest.raises(type(error)) as exc:
        m.measure(action, None, CPU, clock=clock, ram=ram)
    assert exc.value is error
    assert classify_error(exc.value, "measure") == 5
    failure = m.failure_of(error)
    assert failure.issues[0].stage == stage
    row = failure.partial.row()
    assert row["speed"] is None and row["ram_max_observed"] == 42
    expected = [dict(offset_ns=10_000_000, kind="internal", code=5)]
    assert row["ram_errors"] == (expected if stage == "internal" else [])


@pytest.mark.parametrize("bad", [True, -3, 5.0, None])
def test_bad_ram(bad):
    with pytest.raises(ValueError) as exc:
        run_once(values=(10, bad))
    failure = m.failure_of(exc.value)
    assert failure.issues[0].stage == "final"
    assert failure.partial.row()["ram_errors"] == []


def test_thread_start_failure(monkeypatch):
    action = Mock()
    start = Mock(side_effect=RuntimeError("start"))
    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError, match="start") as exc:
        run_once(action=action)
    assert m.failure_of(exc.value).partial.t0 is None
    action.assert_not_called()


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_clock_exception(position):
    times = [99, 100, 200, 201]
    times[position] = KeyboardInterrupt()
    action = Mock()
    with pytest.raises(KeyboardInterrupt) as exc:
        run_once(action=action, times=times)
    partial = m.failure_of(exc.value).partial
    assert partial.failed and partial.row()["speed"] is None
    assert partial.row()["ram_baseline"] == 20
    assert action.call_count == int(position >= 2)


FakeOOM = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})


@pytest.mark.parametrize("ram_first", [True, False], ids=["ram-first", "operation-first"])
@pytest.mark.parametrize(
    "error_type, code",
    [(KeyboardInterrupt, 130), (MemoryError, 4), (FakeOOM, 4), (RuntimeError, 5)],
)
def test_joint_failures(ram_first, error_type, code):
    from clip_lab.artifacts.runs import classify_error

    owner = threading.current_thread()
    reading, release = threading.Event(), threading.Event()
    ticks = iter((99, 100, 25_000_100, 25_000_101))
    counter_error = windows_error()
    operation_error = error_type("операция")

    def clock():
        if threading.current_thread() is not owner:
            return 10_000_100
        tick = next(ticks)
        if tick == 25_000_100:  # t1 запрашивается после регистрации сбоя операции.
            release.set()
            assert sampler.done.wait(5)
        return tick

    def ram():
        if threading.current_thread() is owner:
            return 42
        reading.set()
        if not ram_first:
            assert release.wait(5)
        raise counter_error

    def operation(_):
        assert (sampler.done if ram_first else reading).wait(5)
        raise operation_error

    sampler = m._Sampler(clock, ram)
    action = Mock(side_effect=operation)
    with patch.object(m, "_Sampler", return_value=sampler), pytest.raises(error_type) as exc:
        m.measure(action, None, CPU, clock=clock, ram=ram)
    action.assert_called_once_with(None)
    failure = m.failure_of(exc.value)
    expected = [("internal", counter_error), ("operation", operation_error)]
    assert [(i.stage, i.error) for i in failure.issues] == (
        expected if ram_first else expected[::-1]
    )
    row = failure.partial.row()
    assert row["ram_baseline"] == row["ram_final"] == 42
    assert row["ram_errors"] == [dict(offset_ns=10_000_000, kind="internal", code=5)]
    assert row["status"] == "failed" and row["speed"] is None
    assert exc.value is operation_error
    assert classify_error(exc.value, "measure") == code
    others = [run_once(replace(CPU, number=n)).repeat for n in range(2, 11)]
    with pytest.raises(ValueError, match="Сбой"):
        m.summarize([failure.partial, *others])


@pytest.mark.parametrize(
    "error_type, code",
    [(RuntimeError, 4), (MemoryError, 4), (FakeOOM, 4), (KeyboardInterrupt, 130)],
)
def test_operation_failure_and_secondary_errors(error_type, code):
    from clip_lab.artifacts.runs import classify_error

    primary = error_type("операция")
    action = Mock(side_effect=primary)
    cuda = fake_cuda()
    cuda.synchronize.side_effect = [None, RuntimeError("sync")]
    cuda.max_memory_allocated.side_effect = ValueError("peak")
    with pytest.raises(error_type) as exc:
        run_once(GPU, action=action, values=(7, RuntimeError("final")), cuda=cuda)
    assert exc.value is primary and classify_error(primary, "compute") == code
    action.assert_called_once_with("input")
    assert cuda.synchronize.call_args_list == [call(2), call(2)]
    failure = m.failure_of(primary)
    assert [issue.stage for issue in failure.issues] == [
        "operation",
        "synchronize",
        "final",
        "peak_allocated",
    ]
    row = failure.partial.row()
    assert row["status"] == "failed" and row["speed"] is None
    assert row["ram_baseline"] == 7 and row["ram_errors"] == []
    assert row["peak_allocated"] is None and row["peak_reserved"] == 30
    assert not workers()
    assert run_once().repeat.row()["status"] == "completed"


@pytest.mark.parametrize(
    "method, started",
    [
        ("synchronize", False),
        ("reset_peak_memory_stats", False),
        ("memory_allocated", False),
        ("memory_reserved", False),
        ("synchronize", True),
        ("max_memory_allocated", True),
        ("max_memory_reserved", True),
    ],
)
def test_cuda_failure(method, started):
    from clip_lab.artifacts.runs import classify_error

    cuda = fake_cuda()
    action = Mock()
    error = RuntimeError(method)
    getattr(cuda, method).side_effect = (
        [None, error] if method == "synchronize" and started else error
    )
    with pytest.raises(RuntimeError) as exc:
        run_once(GPU, cuda=cuda, action=action)
    assert exc.value is error and classify_error(error, "measure") == 5
    assert action.call_count == int(started)
    row = m.failure_of(error).partial.row()
    assert row["status"] == "failed" and row["speed"] is None
    if method == "memory_reserved":
        assert row["allocated"] == 10 and row["reserved"] is None
    if method == "synchronize" and started:
        assert row["ram_final"] == 30


@pytest.mark.parametrize(
    "counter, value",
    [
        ("memory_allocated", 16),
        ("max_memory_allocated", 31),
        ("max_memory_allocated", 9),
        ("max_memory_reserved", 14),
    ],
)
def test_no_correction_of_inconsistent_vram(counter, value):
    cuda = fake_cuda()
    getattr(cuda, counter).return_value = value
    with pytest.raises(ValueError) as exc:
        run_once(GPU, cuda=cuda)
    partial = m.failure_of(exc.value).partial
    field = counter.replace("max_memory_", "peak_").removeprefix("memory_")
    assert getattr(partial.vram, field) == value
    assert partial.failed and partial.row()["speed"] is None


def test_known_series_and_warmup():
    warmups = [
        run_once(replace(CPU, number=i, phase="warmup"), values=(999, 999)).repeat
        for i in range(1, 6)
    ]
    assert all(r.row()["speed"] is None for r in warmups)
    series = []
    for n in range(1, 11):
        end = 100 + n * 10**9
        out = run_once(replace(CPU, number=n), times=(99, 100, end, end + 1), values=(n, 2 * n))
        assert out.repeat.row()["speed"] == 32 / n
        series.append(out.repeat)
    summary = m.summarize(series)
    assert summary == dict(
        median_ns=5_500_000_000,
        mean_ns=5_500_000_000,
        min_ns=10**9,
        max_ns=10**10,
        std_ns=pytest.approx(8.25**0.5 * 10**9),
        median_speed=(32 / 5 + 32 / 6) / 2,
        ram_max_observed=20,
        peak_allocated=None,
        peak_reserved=None,
    )
    assert summary["median_speed"] != 32 / 5.5
    with pytest.raises(ValueError):
        m.summarize(warmups + series)
    with pytest.raises(ValueError):
        m.summarize(warmups * 2)


@pytest.fixture
def series():
    return [run_once(replace(GPU, number=n), cuda=fake_cuda()).repeat for n in range(1, 11)]


@pytest.mark.parametrize(
    "change",
    [
        dict(operation="texts"),
        dict(cuda_index=1),
        dict(cuda_index=None),
        dict(batch_size=16),
        dict(attempt="retry"),
        dict(conditions="cold-cache"),
        dict(conditions="conditions-2"),
        dict(phase="warmup"),
        dict(number=1),
    ],
)
def test_mixed_series(series, change):
    series[1] = replace(series[1], policy=replace(series[1].policy, **change))
    with pytest.raises(ValueError):
        m.summarize(series)


def test_failed_missing_duplicate_or_reordered(series):
    with pytest.raises(MemoryError) as exc:
        run_once(GPU, action=Mock(side_effect=MemoryError()), cuda=fake_cuda())
    failed = m.failure_of(exc.value).partial
    for bad in (
        [],
        series[:-1],
        series + series[:1],
        series[::-1],
        [series[0], *series[:-1]],
        [failed, *series[1:]],
    ):
        with pytest.raises(ValueError):
            m.summarize(bad)


@pytest.mark.parametrize(
    "result, actual",
    [
        ("mmap", None),
        (m.BuildResult(None, 128), 128),
        (m.BuildResult("partial", 7), 7),
        (m.BuildResult("invalid", True), None),
    ],
)
def test_gallery_requires_build_result_and_actual_count(result, actual):
    with pytest.raises(ValueError) as exc:
        run_once(replace(CPU, operation="gallery_build"), action=lambda _: result)
    row = m.failure_of(exc.value).partial.row()
    assert row["encoded_rows"] == actual and row["status"] == "failed"
    assert row["speed"] is None and "run_sha256" not in row


def test_manager_validates_synthetic_cuda_series():
    # Только проверки A в памяти. Квитанции ниже — искусственные поля после record_repeat.
    from clip_lab.artifacts import runs

    counts = {"image_batch": 10, "texts": 10, "gallery_build": 3}
    plan = dict(operations=list(counts), repeats=counts, batch_size=32, count=128, device="cuda")
    rows = []
    summaries = {}
    for operation, count in counts.items():
        group = []
        build = operation == "gallery_build"
        units = {"image_batch": 32, "texts": 3, "gallery_build": 128}[operation]
        for n in range(1, count + 1):
            policy = replace(GPU, operation=operation, number=n)
            cuda = fake_cuda()
            cuda.max_memory_allocated.return_value = 19 + n
            cuda.max_memory_reserved.return_value = 51 - n
            receipt = f"{n:064x}" if build else None
            action = Mock(return_value=m.BuildResult(receipt, 128) if build else "matrix")
            out = run_once(
                policy,
                action=action,
                times=(99, 100, 100 + n, 101 + n),
                cuda=cuda,
                values=(20, 30 + n),
            )
            action.assert_called_once_with("input")
            assert not workers()
            row = out.repeat.row()
            assert "run_sha256" not in row and row["speed"] == units * 10**9 / n
            assert row["cache"] == ("fresh" if build else "ram")
            assert row["encoded_rows"] == (128 if build else None)
            assert row["build"] == (n if build else None)
            if build:
                assert out.result.output == receipt
            rows.append(row | dict(run_sha256=receipt))
            group.append(out.repeat)
            del out
        summary = m.summarize(group)
        assert summary["peak_allocated"] == 19 + count
        assert summary["peak_reserved"] == 50 and summary["ram_max_observed"] == 30 + count
        summaries[operation] = summary
    report = dict(effective=plan, repeats=rows, summary=summaries)
    assert len(rows) == 23
    runs._measurements(report)
    with pytest.raises(runs.ReportError, match="квитанция"):
        runs._measurements(report | dict(repeats=rows[:-1] + [rows[-1] | dict(run_sha256=None)]))
    summaries["texts"]["std_ns"] = 0
    with pytest.raises(runs.ReportError, match="сводка"):
        runs._measurements(report)


def test_failure_compatibility_with_manager():
    from clip_lab.artifacts import runs

    plan = dict(
        operations=["image_batch", "gallery_build"],
        repeats={"image_batch": 1, "gallery_build": 1},
        batch_size=32,
        count=128,
        device="cuda",
    )
    with pytest.raises(OSError) as exc:
        run_once(GPU, values=(20, windows_error()), cuda=fake_cuda())
    row = m.failure_of(exc.value).partial.row()
    runs._repeat(plan, row | dict(run_sha256=None), 0)
    with pytest.raises(MemoryError) as exc:
        run_once(
            replace(GPU, operation="gallery_build"),
            action=Mock(side_effect=MemoryError()),
            cuda=fake_cuda(),
        )
    row = m.failure_of(exc.value).partial.row()
    assert row["encoded_rows"] is None
    runs._repeat(plan, row | dict(run_sha256=None), 1)
    with pytest.raises(runs.ReportError, match="строки при сбое"):
        runs._repeat(plan, row | dict(run_sha256=None, encoded_rows=129), 1)


def test_clock_lost_during_api_failure():
    primary = windows_error()
    secondary = RuntimeError("метка")
    with pytest.raises(OSError) as exc:
        run_once(times=(99, 100, 200, secondary), values=(7, primary))
    failure = m.failure_of(exc.value)
    assert [issue.error for issue in failure.issues] == [primary, secondary]
    assert failure.partial.row()["ram_errors"] == []


@pytest.mark.parametrize("stage", ["stop", "start", "wait", "join"])
def test_interrupted_cleanup(monkeypatch, stage):
    from clip_lab.artifacts.runs import classify_error

    before_start = stage == "start"
    first = windows_error() if before_start else MemoryError("операция")
    interrupt = KeyboardInterrupt(stage)
    action = Mock(side_effect=first)
    ram = Mock(side_effect=[first] if before_start else [20, 30])
    clock = fake_clock()
    sampler = m._Sampler(clock, ram)
    stop, start, join = sampler.stop.set, sampler.start.set, sampler.thread.join
    target, method = {
        "stop": (sampler.stop, "set"),
        "start": (sampler.start, "set"),
        "wait": (sampler.done, "wait"),
        "join": (sampler.thread, "join"),
    }[stage]
    original = getattr(target, method)
    interrupted = False

    def interrupt_once(*args, **kwargs):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise interrupt
        return original(*args, **kwargs)

    # Попытка второго измерения из работника перед подтверждением завершения.
    done = sampler.done.set
    rejected = threading.Event()

    def finish():
        try:
            if m.MEASUREMENT_WINDOW.locked():
                run_once()
        except RuntimeError as err:
            if "занято" in str(err):
                rejected.set()
        finally:
            done()

    monkeypatch.setattr(target, method, interrupt_once)
    monkeypatch.setattr(sampler.done, "set", finish)
    try:
        with (
            patch.object(m, "_Sampler", return_value=sampler),
            pytest.raises(KeyboardInterrupt) as exc,
        ):
            m.measure(action, None, CPU, clock=clock, ram=ram)
        failure = m.failure_of(exc.value)
        assert not sampler.thread.is_alive() and not m.MEASUREMENT_WINDOW.locked()
        assert failure is not None
        assert (
            interrupted and exc.value is interrupt and classify_error(exc.value, "measure") == 130
        )
        assert rejected.is_set() and not workers()
        assert sampler.stop.is_set() and sampler.start.is_set()
        assert [i.stage for i in failure.issues] == [
            "baseline" if before_start else "operation",
            stage,
        ]
        assert [i.error for i in failure.issues] == [first, interrupt]
        assert action.call_count == int(not before_start)
        row = failure.partial.row()
        assert row["status"] == "failed" and row["speed"] is None
        if before_start:
            assert failure.partial.t0 is None and row["ram_samples"] == []
        else:
            assert (row["ram_baseline"], row["ram_final"], row["duration_ns"]) == (20, 30, 100)
    finally:
        # Даже на исходной ревизии сбой проверки не оставляет ожидающий поток.
        stop()
        start()
        if sampler.thread.ident is not None:
            join(5)
            assert not sampler.thread.is_alive()
    assert run_once().repeat.row()["status"] == "completed"


@pytest.mark.parametrize("stage", ["start", "stop"])
def test_persistent_signal_failure(stage):
    observed = threading.Event()

    def clock():
        observed.set()
        return 100

    sampler = m._Sampler(clock, lambda: 10)
    stop, start = sampler.stop.set, sampler.start.set
    close = threading.Thread(target=sampler.close)
    sampler.thread.start()
    try:
        assert sampler.ready.wait(5)
        if stage == "stop":
            sampler.t0 = 100
            start()
            assert observed.wait(5)
        with patch.object(getattr(sampler, stage), "set", side_effect=RuntimeError) as signal:
            close.start()
            close.join(5)
            assert not close.is_alive() and not sampler.thread.is_alive()
            assert signal.call_count == 2
            assert [i.stage for i in sampler.issues] == [stage, stage]
    finally:
        stop()
        start()
        sampler.thread.join(5)
        if close.ident is not None:
            close.join(5)


def test_prepared_worker_and_interrupted_join(monkeypatch):
    original_join = threading.Thread.join
    original_poll = m._Sampler._poll
    state = []

    def poll(sampler):
        state.append(sampler)
        original_poll(sampler)

    def join(worker):
        if not hasattr(worker, "retried"):
            worker.retried = True
            raise KeyboardInterrupt()
        original_join(worker)

    def ram():
        assert state[0].ready.is_set()
        assert state[0].start.is_set() == (state[0].t0 is not None)
        return 42

    monkeypatch.setattr(m._Sampler, "_poll", poll)
    monkeypatch.setattr(threading.Thread, "join", join)
    with pytest.raises(KeyboardInterrupt) as exc:
        m.measure(lambda x: x, "x", CPU, clock=fake_clock(), ram=ram)
    assert not state[0].thread.is_alive()
    failure = m.failure_of(exc.value)
    assert failure.issues[0].stage == "join"
    assert failure.partial.row()["speed"] is None


def test_simultaneous_measurement_rejected_before_cuda():
    entered = threading.Event()
    release = threading.Event()
    completed = []

    def action(_):
        entered.set()
        assert release.wait(5)
        return 1

    def first():
        completed.append(run_once(GPU, action=action, cuda=fake_cuda()).result)

    other = threading.Thread(target=first)
    other.start()
    try:
        assert entered.wait(5)
        cuda = fake_cuda()
        with pytest.raises(RuntimeError, match="занято"):
            run_once(GPU, cuda=cuda)
        assert not cuda.mock_calls
    finally:
        release.set()
        other.join(5)
    assert not other.is_alive() and completed == [1]
