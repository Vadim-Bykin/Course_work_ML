"""U9/U15. Реальные потоки C1, искусственные входы, часы, RAM и CUDA."""

import json
import threading
import weakref
from unittest.mock import Mock, patch

import numpy as np
import pytest

from clip_lab.clip_encoder import EmbeddingBatch
from clip_lab.datasets import ImageSample
from clip_lab.experiments import calibration as c
from clip_lab.experiments import measurements as m

ORDERS = ("XY", "YX", "XY", "YX", "YX", "XY")
VARIANTS = "".join(ORDERS)
CONTROL = [(1_000_000, t) for t in (880_000, 1_040_000, 1_060_000, 1_160_000)]
IDS = ("a", "b")


def samples():
    return tuple(ImageSample(key, np.full((2, 3, 3), i, np.uint8)) for i, key in enumerate(IDS))


def encode(batch):
    return EmbeddingBatch(tuple(i.sample_id for i in batch), np.eye(2, 512, dtype=np.float32))


def workers():
    return [t for t in threading.enumerate() if t.name == "clip-lab-ram"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("Доступ к оборудованию"))
    monkeypatch.setattr(m, "WorkingSet", forbidden)
    monkeypatch.setattr(m, "_torch_cuda", forbidden)
    yield
    forbidden.assert_not_called()
    assert not workers() and not m.MEASUREMENT_WINDOW.locked()


class Simulation:
    def __init__(self, pairs=CONTROL, internal=()):
        self.main = threading.current_thread()
        self.trace = []
        self.ready = threading.Event()
        self.internal = internal
        self.ticks = iter(self.schedule(pairs))
        self.calls = 0

    def schedule(self, pairs):
        start = 100
        # Большие разности прогрева должны исчезнуть из сводки.
        times = [(10, 40_000_000), (20, 40_000_000), *pairs]
        for order, (off, on) in zip(ORDERS, times, strict=True):
            for variant in order:
                duration = off if variant == "X" else on
                if variant == "Y":
                    yield "baseline", start - 1
                yield "t0", start
                yield "t1", start + duration
                if variant == "Y":
                    yield "final", start + duration + 2
                start += duration + 20

    def clock(self):
        if threading.current_thread() is not self.main:
            return self.start + (10_000_000 if self.poll else 0)
        label, tick = next(self.ticks)
        self.trace.append(label)
        if label == "t0":
            self.start = tick
            self.poll = self.calls in self.internal
            self.ready.clear()
        return tick

    def ram(self):
        assert len(workers()) == 1
        if threading.current_thread() is not self.main:
            self.ready.set()
            return 500
        self.trace.append("ram")
        return 40

    def operation(self, batch):
        variant = VARIANTS[self.calls]
        self.calls += 1
        assert len(workers()) == int(variant == "Y")
        if self.poll:
            assert self.ready.wait(5)
        self.trace.append(variant)
        return encode(batch)

    def run(self, **changes):
        args = dict(
            operation=self.operation,
            inputs=samples(),
            attempt="demo",
            conditions={"platform": "synthetic"},
            batch_size=2,
            cuda_index=None,
            ram=self.ram,
            clock=self.clock,
        )
        return c.calibrate(**(args | changes))


def rows(report):
    return [r for phase in ("warmup", "measurement") for p in report[phase] for r in p["calls"]]


def test_program_and_control_example():
    sim = Simulation(internal={1, 2})
    with (
        patch.object(m, "_Sampler", wraps=m._Sampler) as sampler,
        patch.object(m, "summarize", side_effect=AssertionError),
    ):
        report = sim.run()
    assert sampler.call_count == 6 and sim.calls == 12
    assert report["status"] == "completed" and not report["errors"]
    assert report["attempt"] == "demo" and report["ram_step_ns"] == 10_000_000
    assert [i["id"] for i in report["inputs"]] == list(IDS)
    assert [p["order"] for p in report["warmup"]] == ["XY", "YX"]
    assert all(r["speed"] is None for r in rows(report)[:4])
    pairs = report["measurement"]
    assert [p["order"] for p in pairs] == ["XY", "YX", "YX", "XY"]
    assert [(p["t_off_ns"], p["t_on_ns"]) for p in pairs] == CONTROL
    assert [p["d_ns"] for p in pairs] == [-120_000, 40_000, 60_000, 160_000]
    assert [p["abs_d_ns"] for p in pairs] == [120_000, 40_000, 60_000, 160_000]
    assert [p["r_percent"] for p in pairs] == [-12, 4, 6, 16]
    analysis = report["analysis"]
    assert analysis["medians"] == {
        "all": dict(d_ns=50_000, r_percent=5),
        "XY": dict(d_ns=20_000, r_percent=2),
        "YX": dict(d_ns=50_000, r_percent=5),
    }
    assert not analysis["timing_signal"] and not analysis["above_5_percent"]
    assert analysis["insufficient_coverage"] and report["review_required"]
    assert analysis["outputs_identical"] and not report["counter_error"]
    for row, variant in zip(rows(report), VARIANTS, strict=True):
        assert row["variant"] == variant and row["allocated"] is None
        assert row["duration_ns"] == row["t1_ns"] - row["t0_ns"]
        assert row["output"]["max_delta"] == 0
        if variant == "X":
            assert not any(key.startswith("ram") for key in row)
        elif row["phase"] == "measurement":
            assert row["ram_boundaries_only"]
            assert row["ram_intervals_ns"] == [row["duration_ns"] + 3]
    assert "vectors" not in json.dumps(report, allow_nan=False)


def test_same_cuda_window_and_outputs_released():
    sim = Simulation()
    cuda = Mock(spec=m.Cuda)
    before = ["synchronize", "reset_peak_memory_stats", "memory_allocated", "memory_reserved"]
    after = ["max_memory_allocated", "max_memory_reserved"]

    def counter(name, value):
        def read(index):
            assert index == 3 and m.MEASUREMENT_WINDOW.locked()
            if name in after:
                assert not workers()
            sim.trace.append(name)
            return value

        return read

    for name, value in zip(before + after, (None, None, 10, 20, 30, 40), strict=True):
        getattr(cuda, name).side_effect = counter(name, value)
    batch = samples()
    previous = []

    def operation(items):
        assert items is batch and all(ref() is None for ref in previous)
        with pytest.raises(RuntimeError, match="занято"):
            m.measure(encode, items, m.Policy("image_batch", "id", "v1", 2, None, 1))
        output = sim.operation(items)
        previous.append(weakref.ref(output.vectors))
        return output

    report = sim.run(operation=operation, inputs=batch, cuda_index=3, cuda=cuda)
    assert report["cuda_index"] == 3
    assert all(ref() is None for ref in previous)
    expected = []
    for row, variant in zip(rows(report), VARIANTS, strict=True):
        expected.extend(before)
        if variant == "Y":
            expected.extend(["ram", "baseline"])
        expected.extend(["t0", variant, "synchronize", "t1"])
        if variant == "Y":
            expected.extend(["ram", "final"])
        expected.extend(after)
        assert [row[k] for k in ("allocated", "reserved", "peak_allocated", "peak_reserved")] == [
            10,
            20,
            30,
            40,
        ]
    assert sim.trace == expected


@pytest.mark.parametrize("change", [-6, -5, 0, 5, 6])
def test_signed_threshold_and_partial_coverage(change):
    report = Simulation([(100_000_000, (100 + change) * 1_000_000)] * 4, internal={6}).run()
    analysis = report["analysis"]
    assert analysis["medians"]["all"]["r_percent"] == change
    assert analysis["above_5_percent"] == (abs(change) > 5)
    assert not analysis["opposite_r"] and not analysis["insufficient_coverage"]
    assert report["review_required"] == (abs(change) > 5)
    y = rows(report)[6]
    assert not y["ram_boundaries_only"] and y["ram_internal_count"] == 1
    assert y["ram_samples"][1] == dict(kind="internal", offset_ns=10_000_000, bytes=500)
    assert y["ram_max_observed"] == 500 and y["ram_delta"] == 460


@pytest.mark.parametrize("scale", [1, -1])
def test_signals_differ_by_order(scale):
    # XY: -1%, +2% при -10 и +2 нс. YX: -1%, -1% при -1 и -1 нс.
    pairs = [(off, off + d * scale) for off, d in [(1000, -10), (100, -1), (100, -1), (100, 2)]]
    report = Simulation(pairs).run()
    analysis = report["analysis"]
    assert analysis["opposite_r"] and not analysis["opposite_d"]
    assert analysis["sign_tests_disagree"] and analysis["timing_signal"]
    assert not analysis["above_5_percent"] and report["status"] == "completed"
    assert analysis["off"] == dict(
        min_ns=100, max_ns=1000, range_ns=900, std_ns=pytest.approx(389.7114317029974)
    )


def test_opposite_d_alone_and_zero_relative_median():
    analysis = Simulation([(1000, 990), (100, 101), (100, 101), (100, 101)]).run()["analysis"]
    assert analysis["opposite_d"] and not analysis["opposite_r"]
    assert analysis["medians"]["XY"]["r_percent"] == 0
    assert analysis["sign_tests_disagree"] and not analysis["timing_signal"]


@pytest.mark.parametrize(
    "damage", ["truncated", "duplicate", "missing", "reversed", "failed", "time"]
)
def test_incomplete_or_duplicated_series(damage):
    report = Simulation().run()
    pairs = report["measurement"]
    calls = pairs[0]["calls"]
    if damage == "truncated":
        report["warmup"].pop()
    elif damage == "duplicate":
        pairs[2] = pairs[1]
    elif damage == "missing":
        calls.pop()
    elif damage == "reversed":
        calls.reverse()
    elif damage == "failed":
        calls[1]["status"] = "failed"
    else:
        calls[1]["duration_ns"] += 1
    with pytest.raises(ValueError):
        c._analyze(report)


def partial(exc, count):
    report = c.calibration_of(exc)
    assert report["analysis"] is None and report["review_required"]
    assert report["status"] == ("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
    assert len(rows(report)) == count
    if count:
        assert rows(report)[-1]["status"] == "failed" and rows(report)[-1]["speed"] is None
    json.dumps(report, allow_nan=False)
    assert not workers() and not m.MEASUREMENT_WINDOW.locked()
    return report


@pytest.mark.parametrize("damage", ["ids", "shape", "dtype", "nan", "inf", "norm", "input"])
def test_invalid_output_or_changed_pixels(damage):
    sim = Simulation()

    def operation(batch):
        output = sim.operation(batch)
        if sim.calls == 6:
            v = output.vectors
            if damage == "ids":
                return EmbeddingBatch(IDS[::-1], v)
            if damage == "shape":
                return EmbeddingBatch(IDS, v[:, :511])
            if damage == "dtype":
                return EmbeddingBatch(IDS, v.astype(np.float64))
            if damage == "input":
                batch[0].image.fill(17)
            else:
                v[0, 0] = {"nan": np.nan, "inf": np.inf, "norm": 0}[damage]
        return output

    with pytest.raises(ValueError) as raised:
        sim.run(operation=operation)
    assert partial(raised.value, 6)["errors"][0]["stage"] == (
        "inputs" if damage == "input" else "output"
    )
    assert sim.calls == 6


def test_output_delta_and_hash_without_new_threshold():
    sim = Simulation([(30_000_000, 30_000_000)] * 4, internal={5})

    def operation(batch):
        output = sim.operation(batch)
        if sim.calls == 5:
            output.vectors[1, 2] = 1e-7
        return output

    report = sim.run(operation=operation)
    assert not report["analysis"]["outputs_identical"] and report["review_required"]
    assert not report["analysis"]["timing_signal"]
    check = rows(report)[4]["output"]
    assert check["at"] == (1, 2) and check["max_delta"] == float(np.float32(1e-7))
    assert check["sha256"] != rows(report)[0]["output"]["sha256"]


@pytest.mark.parametrize("times", [(0, 1), (2, -1)])
def test_bad_duration_stops_without_replacement(times):
    sim = Simulation([times, *CONTROL[1:]])
    with pytest.raises(ValueError, match="длительность") as raised:
        sim.run()
    row = rows(partial(raised.value, 5 if times[0] == 0 else 6))[-1]
    assert row["duration_ns"] is None and row["t1_ns"] <= row["t0_ns"]


@pytest.mark.parametrize("invalid", ["size", "duplicate", "rgb"])
def test_invalid_inputs_before_window(invalid):
    a, b = samples()
    bad = {"size": (a,), "duplicate": (a, a), "rgb": (a, ImageSample("b", b.image[:, :, 0]))}
    sim = Simulation()
    with pytest.raises(ValueError) as raised:
        sim.run(inputs=bad[invalid])
    assert partial(raised.value, 0)["errors"][0]["stage"] == "inputs"
    assert not sim.calls


def test_counter_error_before_t0():
    error = OSError("счётчик")
    error.winerror = 5
    sim = Simulation()
    with pytest.raises(OSError) as raised:
        sim.run(ram=Mock(side_effect=error))
    assert raised.value is error and sim.calls == 1
    report = partial(error, 2)
    assert report["counter_error"] and report["errors"][0]["winerror"] == 5
    assert report["errors"][0]["stage"] == "baseline"
    assert rows(report)[-1]["t0_ns"] is None


def test_internal_counter_failure_followed_by_cuda_oom():
    sim = Simulation(internal={1})
    cuda = Mock(spec=m.Cuda)
    cuda.memory_allocated.return_value = cuda.memory_reserved.return_value = 10
    cuda.max_memory_allocated.return_value = cuda.max_memory_reserved.return_value = 20
    oom = type("OutOfMemoryError", (RuntimeError,), {"__module__": "torch.cuda"})("OOM")
    counter = OSError("Working Set")
    counter.winerror = 5

    def ram():
        if threading.current_thread() is not sim.main:
            raise counter
        return 40

    def operation(batch):
        if sim.calls == 0:
            return sim.operation(batch)
        assert sampler.done.wait(5)
        raise oom

    sampler = m._Sampler(sim.clock, ram)
    with patch.object(m, "_Sampler", return_value=sampler), pytest.raises(RuntimeError) as raised:
        sim.run(operation=operation, cuda_index=3, cuda=cuda, ram=ram)
    assert raised.value is oom
    report = partial(oom, 2)
    assert report["counter_error"]
    assert [(i["stage"], i["primary"]) for i in report["errors"]] == [
        ("internal", False),
        ("operation", True),
    ]
    row = rows(report)[-1]
    assert row["peak_reserved"] == 20
    assert row["ram_errors"] == [dict(offset_ns=10_000_000, kind="internal", code=5)]
    assert [r["value"] for r in row["raw_readings"]] == [40, 40]


def test_control_excluded_from_d09_even_with_ten_rows():
    controls = [
        m._run(
            encode,
            samples(),
            m.Policy("image_batch", "id", "fixed", 2, None, n),
            iter((0, 10)).__next__,
            None,
            None,
            sample_ram=False,
        ).repeat
        for n in range(1, 11)
    ]
    with pytest.raises(ValueError, match="D09"):
        m.summarize(controls)


@pytest.mark.parametrize("variant", ["X", "Y"])
@pytest.mark.parametrize("kind", [MemoryError, KeyboardInterrupt])
def test_operation_error_and_secondary_counter_failure(kind, variant):
    sim = Simulation()
    error = kind("операция")

    def fail(batch):
        output = sim.operation(batch)
        if VARIANTS[sim.calls - 1] == variant:
            raise error
        return output

    with pytest.raises(kind) as raised:
        sim.run(operation=fail, ram=Mock(side_effect=[50, OSError("счётчик")]))
    assert raised.value is error
    report = partial(error, 1 if variant == "X" else 2)
    assert report["counter_error"] == (variant == "Y")
    assert [i["stage"] for i in report["errors"]] == (
        ["operation"] if variant == "X" else ["operation", "final"]
    )
    assert report["errors"][0]["primary"]
    assert m.failure_of(error).issues[0].error is error
    assert Simulation().run()["status"] == "completed"


def test_cleanup_interrupt_takes_priority(monkeypatch):
    original = m._Sampler.close
    interrupt = KeyboardInterrupt("join")

    def close(sampler):
        join = sampler.thread.join
        calls = iter((interrupt, None))

        def interrupted():
            if next(calls):
                raise interrupt
            join()

        monkeypatch.setattr(sampler.thread, "join", interrupted)
        original(sampler)

    monkeypatch.setattr(m._Sampler, "close", close)
    sim = Simulation()
    with pytest.raises(KeyboardInterrupt) as raised:
        sim.run(operation=Mock(side_effect=[encode(samples()), MemoryError("OOM")]))
    assert raised.value is interrupt
    report = partial(interrupt, 2)
    assert [(i["stage"], i["primary"]) for i in report["errors"]] == [
        ("operation", False),
        ("join", True),
    ]
    assert rows(report)[-1]["ram_final"] == 40
