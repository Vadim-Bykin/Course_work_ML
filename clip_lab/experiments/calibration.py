"""Отдельная калибровка опроса RAM для одного пакета изображений (D09)."""

import hashlib
import json
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from fractions import Fraction

import numpy as np

from clip_lab.clip_encoder import EmbeddingBatch
from clip_lab.clip_encoder.validation import DIM, NORM_TOL
from clip_lab.datasets import ImageSample

from . import measurements as m

_PLAN = {"warmup": ("XY", "YX"), "measurement": ("XY", "YX", "YX", "XY")}


def _inputs(batch: tuple[ImageSample, ...]) -> list[dict]:
    items = []
    for item in batch:
        if not isinstance(item, ImageSample) or not isinstance(item.sample_id, str):
            raise ValueError("Ожидался ImageSample со строковым ID")
        rgb = item.image
        if (
            not item.sample_id.strip()
            or not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[-1] != 3
            or min(rgb.shape) < 1
        ):
            raise ValueError("Нужны непустые ID и RGB uint8 HWC")
        items.append(
            dict(
                id=item.sample_id, shape=rgb.shape, sha256=hashlib.sha256(rgb.tobytes()).hexdigest()
            )
        )
    return items


def _check_output(
    output: EmbeddingBatch, ids: tuple[str, ...], reference: np.ndarray | None, row: dict
) -> np.ndarray:
    if not isinstance(output, EmbeddingBatch) or output.ids != ids:
        raise ValueError("Неверный результат или порядок ID")
    values = output.vectors
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.shape != (len(ids), DIM)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Ожидалась конечная матрица FP32 ({len(ids)}, {DIM}) на CPU")
    error = float(np.abs(np.linalg.norm(values.astype(np.float64), axis=1) - 1).max())
    row["output"] = dict(sha256=hashlib.sha256(values.tobytes()).hexdigest(), max_norm_error=error)
    if error > NORM_TOL:
        raise ValueError("Нарушена единичная L2-норма")
    if reference is None:
        reference = values.copy()
    delta = np.abs(values.astype(np.float64) - reference)
    row["output"].update(max_delta=float(delta.max()), at=divmod(int(delta.argmax()), DIM))
    return reference


def _difference(pair: dict) -> dict:
    calls = pair["calls"]
    if [r["variant"] for r in calls] != list(pair["order"]):
        raise ValueError("Неверный состав пары")
    times = {r["variant"]: r["duration_ns"] for r in calls}
    if any(type(t) is not int or t <= 0 for t in times.values()):
        raise ValueError("Нужны положительные длительности")
    off, on = times["X"], times["Y"]
    d = on - off
    return dict(t_off_ns=off, t_on_ns=on, d_ns=d, abs_d_ns=abs(d), r_percent=100 * d / off)


def _analyze(report: dict) -> dict:
    # Не сводим обрывок, дубли или подмену порядка. Доли сравниваем до перевода в float.
    hashes = set()
    for phase, orders in _PLAN.items():
        pairs = report[phase]
        if len(pairs) != len(orders):
            raise ValueError("Неполная или лишняя серия")
        for number, (pair, order) in enumerate(zip(pairs, orders, strict=True), 1):
            if (pair["number"], pair["order"]) != (number, order) or any(
                (r["phase"], r["number"], r["status"]) != (phase, number, "completed")
                or "output" not in r
                for r in pair["calls"]
            ):
                raise ValueError("Нарушена последовательность калибровки")
            if any(pair.get(key) != value for key, value in _difference(pair).items()):
                raise ValueError("Разности не соответствуют длительностям")
            hashes.update(r["output"]["sha256"] for r in pair["calls"])

    pairs = report["measurement"]
    off = [p["t_off_ns"] for p in pairs]
    medians = {}
    for group in ("all", "XY", "YX"):
        subset = [p for p in pairs if group == "all" or p["order"] == group]
        medians[group] = dict(
            d_ns=statistics.median(p["d_ns"] for p in subset),
            r_percent=statistics.median(Fraction(100 * p["d_ns"], p["t_off_ns"]) for p in subset),
        )
    threshold = abs(medians["all"]["r_percent"]) > 5
    xy, yx = medians["XY"], medians["YX"]
    opposite_r = xy["r_percent"] * yx["r_percent"] < 0
    opposite_d = xy["d_ns"] * yx["d_ns"] < 0
    for result in medians.values():
        result["r_percent"] = float(result["r_percent"])
    return dict(
        medians=medians,
        outputs_identical=len(hashes) == 1,
        off=dict(
            min_ns=min(off),
            max_ns=max(off),
            range_ns=max(off) - min(off),
            std_ns=statistics.pstdev(off),
        ),
        above_5_percent=threshold,
        opposite_r=opposite_r,
        opposite_d=opposite_d,
        sign_tests_disagree=opposite_r != opposite_d,
        insufficient_coverage=all(
            r["ram_boundaries_only"] for p in pairs for r in p["calls"] if r["variant"] == "Y"
        ),
        timing_signal=threshold or opposite_r,
    )


def calibration_of(error: BaseException) -> dict | None:
    """Частичный технический отчёт на исходном исключении, включая прерывание."""
    return getattr(error, "_calibration_report", None)


def _record_failure(report: dict, row: dict, stage: str, error: BaseException) -> None:
    failure = m.failure_of(error) if stage == "measure" else None
    if failure is not None:
        repeat = failure.partial
        row.update(repeat.row(), t0_ns=repeat.t0, t1_ns=repeat.t1)
        if row["variant"] == "Y":
            row["raw_internal"] = [asdict(point) for point in failure.raw_internal]
            row["raw_readings"] = [asdict(point) for point in repeat.readings]
    if row:
        row.update(status="failed", speed=None)
    issues = failure.issues if failure is not None else (m.Issue(stage, error),)
    report.update(
        status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
        analysis=None,
        review_required=True,
        counter_error=any(i.stage in ("prepare", "baseline", "internal", "final") for i in issues),
        errors=[
            dict(
                stage=i.stage,
                type=type(i.error).__name__,
                message=str(i.error),
                notes=getattr(i.error, "__notes__", []),
                winerror=getattr(i.error, "winerror", None),
                at_ns=i.at,
                primary=i.error is error,
            )
            for i in issues
        ],
    )
    vars(error)["_calibration_report"] = report


def calibrate(
    operation: Callable[[tuple[ImageSample, ...]], EmbeddingBatch],
    inputs: Sequence[ImageSample],
    *,
    attempt: str,
    conditions: dict[str, str],
    batch_size: int,
    cuda_index: int | None,
    clock: Callable[[], int] = time.perf_counter_ns,
    ram: Callable[[], int] | None = None,
    cuda: m.Cuda | None = None,
) -> dict:
    """Одна попытка без повторного запуска. При сбое см. calibration_of(exc)."""
    if (
        not isinstance(conditions, dict)
        or not conditions
        or not all(type(x) is str and x.strip() for item in conditions.items() for x in item)
    ):
        raise ValueError("Нужен непустой словарь строковых условий")
    policy = m.Policy(
        "image_batch", attempt, json.dumps(conditions, sort_keys=True), batch_size, cuda_index, 1
    )
    report = dict(
        attempt=attempt,
        conditions=conditions.copy(),
        operation=policy.operation,
        batch_size=batch_size,
        cuda_index=cuda_index,
        ram_step_ns=m._STEP,
        warmup=[],
        measurement=[],
        errors=[],
        counter_error=False,
        analysis=None,
    )
    stage, row = "inputs", {}
    try:
        if not isinstance(inputs, Sequence) or len(inputs) != batch_size:
            raise ValueError("Ожидался готовый пакет размера B")
        batch = tuple(inputs)
        if len(batch) != batch_size:
            raise ValueError("Размер пакета изменился")
        report["inputs"] = _inputs(batch)
        ids = tuple(item.sample_id for item in batch)
        if len(set(ids)) != batch_size:
            raise ValueError("Повторные ID")
        reference = None
        for phase, orders in _PLAN.items():
            for number, order in enumerate(orders, 1):
                pair = dict(number=number, order=order, calls=[])
                report[phase].append(pair)
                current = replace(policy, phase=phase, number=number)
                for variant in order:
                    row = dict(variant=variant, phase=phase, number=number)
                    pair["calls"].append(row)
                    stage = "measure"
                    out = m._run(
                        operation, batch, current, clock, ram, cuda, sample_ram=variant == "Y"
                    )
                    stage = "output"
                    row.update(out.repeat.row(), t0_ns=out.repeat.t0, t1_ns=out.repeat.t1)
                    reference = _check_output(out.result, ids, reference, row)
                    del out
                    stage = "inputs"
                    if _inputs(batch) != report["inputs"]:
                        raise ValueError("Изменился входной пакет")
                    row = {}
                stage = "pair"
                pair.update(_difference(pair))
        stage = "analysis"
        analysis = _analyze(report)
        report["analysis"] = analysis
        report["review_required"] = (
            analysis["timing_signal"]
            or analysis["insufficient_coverage"]
            or not analysis["outputs_identical"]
        )
        report["status"] = "completed"
        return report
    except BaseException as exc:
        _record_failure(report, row, stage, exc)
        raise
