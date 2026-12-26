"""Технические отчёты. Источники ожиданий передаются независимо от report.json."""

import errno
import hashlib
import json
import math
import os
import re
import stat
import statistics
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import InitVar, asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from clip_lab.datasets.base import DatasetError, canonical, fingerprint
from clip_lab.datasets.pilot_input import ProfileError
from clip_lab.experiments.measurements import Failure, failure_of
from clip_lab.feature_store import (
    CorruptVersion,
    CreatorReport,
    Expected,
    FeaturePlan,
    FeatureRef,
    IncompatibleVersion,
    Producer,
    StoreError,
    UnconfirmedOrigin,
    open_verified,
    storage,
)
from clip_lab.feature_store.identity import check_run

type Phase = Literal["preflight", "model", "checks", "measure", "publish", "verify"]
_PHASES = ("preflight", "model", "checks", "measure", "publish", "verify")
# D09. Согласованность с validation.COS_TOL проверяет тест без импорта Torch здесь.
_COS_TOL = 1e-6
_COUNTS = {"image_batch": 10, "texts": 10, "gallery_build": 3}
_CONTROLS = (
    "a red circle on a white background",
    "a blue square",
    "a green triangle on a black background",
)


class ReportError(ValueError):
    """Нарушение контракта или отсутствие подтверждения запуска."""


def _require(ok: bool, label: str) -> None:
    if not ok:
        raise ReportError(f"Ошибка проверки отчёта ({label})")


def _fields(obj: dict, names: str) -> None:
    _require(type(obj) is dict and obj.keys() == set(names.split()), names)


def _same(left: object, right: object, label: str) -> None:
    _require(canonical(left) == canonical(right), label)


def _int(x: object, low: int = 0) -> bool:
    return type(x) is int and x >= low


def _number(x: object) -> bool:
    return type(x) in (float, int) and x >= 0


def _hex(value: str, length: int = 64) -> bool:
    return type(value) is str and len(value) == length and bool(re.fullmatch("[a-f0-9]+", value))


def _token(value: str) -> bool:
    return type(value) is str and bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]{0,95}", value))


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _time(value: str) -> datetime:
    _require(type(value) is str and value.endswith("Z"), "UTC")
    result = datetime.fromisoformat(value)
    _require(result.strftime("%Y-%m-%dT%H:%M:%S.%fZ") == value, "UTC")
    return result


def _machine(code: dict, env: dict, device: str) -> None:
    _fields(code, "revision dirty diff_sha256")
    _require(_hex(code["revision"], 40) and type(code["dirty"]) is bool, "Git")
    _require(_hex(code["diff_sha256"]) if code["dirty"] else code["diff_sha256"] is None, "diff")
    _fields(
        env,
        "python libraries locks os cpu ram gpu vram driver runtime requested device "
        "observed_kernel kernel_reason precision tf32 autocast power load cache threads",
    )
    _fields(env["libraries"], "torch torchvision transformers pillow tokenizers numpy safetensors")
    _fields(env["locks"], "requirements.lock")
    _require(_hex(env["locks"]["requirements.lock"]), "lock")
    _require(all(_token(v) for v in env["libraries"].values()), "версии")
    for key in ("os", "cpu", "python", "power", "load", "cache"):
        _require(_token(env[key]), key)
    _require(_int(env["ram"], 1) and _int(env["threads"], 1), "RAM/threads")
    if device == "cuda" or env["gpu"] is not None:
        _require(
            _int(env["vram"], 1) and all(_token(env[k]) for k in ("gpu", "driver", "runtime")),
            "GPU",
        )
    else:
        _require(all(env[k] is None for k in ("vram", "driver", "runtime")), "CPU")
    _require(
        env["requested"] == env["device"] == device
        and env["precision"] == "fp32"
        and env["tf32"] is False
        and env["autocast"] is False,
        "D09",
    )
    kernel = env["observed_kernel"]
    if kernel is None:
        _require(env["kernel_reason"] in ("unavailable", "not_applicable"), "P3-06")
    else:
        _fields(kernel, "name method batch")
        _require(
            env["kernel_reason"] is None
            and _token(kernel["name"])
            and _token(kernel["method"])
            and _int(kernel["batch"], 1),
            "P3-06",
        )


@dataclass(frozen=True, slots=True)
class RunPlan:
    """Доверенные условия. Снимок JSON и неизменяемые планы двух модальностей."""

    images: FeaturePlan
    texts: FeaturePlan
    config: InitVar[dict]
    overrides: InitVar[dict]
    code: InitVar[dict]
    environment: InitVar[dict]
    comparisons: InitVar[dict]
    reuse: tuple[FeatureRef, ...] = ()
    _static: bytes = field(init=False, repr=False)

    @property
    def root(self) -> Path:
        return self.images.root.parent

    @property
    def pilot(self) -> bool:
        return self.images.scope == "pilot"

    def __post_init__(
        self, config: dict, overrides: dict, code: dict, environment: dict, comparisons: dict
    ) -> None:
        i, t = self.images, self.texts
        _require(
            i.modality == "images"
            and t.modality == "texts"
            and i.scope == t.scope
            and i.root == t.root
            and i.root.name == "features",
            "планы",
        )
        _require(
            tuple(x[1] for x in t.records) == _CONTROLS and all(map(_token, t.ids)), "контроли"
        )
        image, text = (json.loads(p._metadata) for p in (i, t))
        model = image["recipe"]["model"]
        compute = image["recipe"]["compute"]
        _machine(code, environment, config["device"])
        _require(all(_token(v) for v in compute.values() if isinstance(v, str)), "compute")
        for meta in (image, text):
            _same(meta["recipe"]["model"], model, "модель")
            _same(meta["recipe"]["compute"], compute, "compute")
            for group in (compute, meta["recipe"]["preprocessing"]):
                for key, value in group["libraries"].items():
                    _require(environment["libraries"][key] == value, "версии рецепта")
        _require(
            _token(model["revision"])
            and all(_token(x["recipe"]["preprocessing"]["revision"]) for x in (image, text)),
            "ревизии",
        )
        source = image["source"]
        _require(_token(source["selection"]), "отбор")
        b, device = config["batch_size"], config["device"]
        _require(_int(b, 1) and device in ("cpu", "cuda"), "устройство и B")
        request = {
            k: compute[k]
            for k in ("software_backend", "attention_policy", "precision", "tf32", "autocast")
        }
        expected = dict(
            schema_version=1,
            series="E0" if self.pilot else "technical",
            protocol="pilot-v1" if self.pilot else "technical-v1",
            model_config="configs/model.json",
            compute_request=request,
            dataset_id=source["dataset_id"],
            split=source["split"],
            selection=source["selection"],
            count=len(i.ids),
            ids_sha256=fingerprint(i.ids),
            controls="e1.2-v1",
            seed=None,
            device=device,
            batch_size=b,
            operations=list(_COUNTS) if self.pilot else [],
        )
        if self.pilot:
            _require(device == "cuda" and len(i.ids) == 128 and b <= 32 and not self.reuse, "E0")
            _require(
                source["dataset_id"] == "bloodmnist_224"
                and source["selection"] == "first-by-id"
                and tuple(sorted(i.ids)) == i.ids,
                "список E0",
            )
            _require(_hex(config["verified_part_sha256"]), "H выписки")
            expected.update(
                verified_part="data/pilot-inputs/bloodmnist-train.json",
                verified_part_sha256=config["verified_part_sha256"],
                tail_count=127,
                tail_ids_sha256=fingerprint(i.ids[:-1]),
                compare_cpu=True,
                ram=dict(method="windows_working_set", interval_ms=10),
            )
        _same(config, expected, "конфигурация")
        _require(type(overrides) is dict and overrides.keys() <= {"device", "batch_size"}, "опции")
        _same(config | overrides, config, "опции")
        _require(type(comparisons) is dict and bool(comparisons), "обязательные проверки")
        for name, spec in comparisons.items():
            _fields(spec, "images texts before after atol rtol limits diagnostics shapes")
            for mode in ("before", "after"):
                triple = spec[mode]
                _require(
                    type(triple) in (tuple, list)
                    and len(triple) == 3
                    and _token(triple[0])
                    and triple[1] in ("cpu", "cuda")
                    and _int(triple[2], 1),
                    "режим плана",
                )
            _require(_token(name) and _number(spec["atol"]) and _number(spec["rtol"]), "сравнение")
            for axis in ("images", "texts"):
                ids = spec[axis]
                _require(
                    type(ids) in (list, tuple)
                    and len(ids) > 0
                    and all(map(_token, ids))
                    and len(set(ids)) == len(ids),
                    "контрольные ID",
                )
            limits = spec["limits"]
            _require(
                type(limits) is dict and all(_token(k) and _number(v) for k, v in limits.items()),
                "численные критерии",
            )
            diagnostics, shapes = spec["diagnostics"], spec["shapes"]
            _require(
                type(diagnostics) in (list, tuple)
                and all(map(_token, diagnostics))
                and len(set(diagnostics)) == len(diagnostics)
                and limits.keys().isdisjoint(diagnostics),
                "диагностические показатели",
            )
            _require(
                type(shapes) is dict
                and shapes.keys() == limits.keys() | set(diagnostics)
                and all(
                    type(shape) in (list, tuple)
                    and len(shape) == 2
                    and all(_int(n, 1) for n in shape)
                    for shape in shapes.values()
                ),
                "формы дельт",
            )
        refs = tuple(self.reuse)
        _require(len({r.modality for r in refs}) == len(refs), "повторные ссылки")
        for ref in refs:
            plan = i if ref.modality == "images" else t
            _require(
                ref.scope == plan.scope
                and ref.compatibility_key == plan.compatibility_key
                and ref.feature_version == plan.pinned_version,
                "закрепление reused",
            )
        object.__setattr__(self, "reuse", refs)
        effective = dict(
            config,
            compute=compute,
            comparisons=comparisons,
            repeats=_COUNTS if self.pilot else {},
            scope=i.scope,
            outputs=[
                (p.modality, p.compatibility_key, p.pinned_version, n) for p, n in self.slots()
            ],
            reuse=[asdict(r) for r in refs],
        )
        inputs = dict(
            source=source,
            ids=i.ids,
            ids_sha256=fingerprint(i.ids),
            tail_ids=i.ids[:-1] if self.pilot else [],
            controls=t.records,
            seed_reason="deterministic",
            model=model["revision"],
            shapes=dict(images=[len(i.ids), 512], texts=[len(t.ids), 512]),
            order="C",
            sha256={
                "config.json": model["config_sha256"],
                "model.safetensors": model["weights_sha256"],
                **image["recipe"]["preprocessing"]["files"],
                **text["recipe"]["preprocessing"]["files"],
            },
            model_fingerprint=image["model_fingerprint"],
            preprocessing={
                p["modality"]: dict(
                    revision=p["recipe"]["preprocessing"]["revision"],
                    fingerprint=p["preprocessing_fingerprint"],
                )
                for p in (image, text)
            },
        )
        object.__setattr__(
            self,
            "_static",
            canonical(
                dict(
                    schema_version=1,
                    config=config,
                    overrides=overrides,
                    effective=effective,
                    config_sha256=fingerprint(effective),
                    code=code,
                    environment=environment,
                    inputs=inputs,
                )
            ),
        )

    def slots(self) -> list[tuple[FeaturePlan, int]]:
        builds = range(1, 4) if self.pilot else (0,)
        return [(self.texts, 0), *((self.images, n) for n in builds)]


def _scores(spec: dict, result: dict) -> tuple[bool, bool]:
    """Сверить переданные ранги и пары с первичными оценками без вызова CLIP."""
    _fields(
        result,
        "scores max at numeric_ok ranks rank_match has_inversions inversions "
        "acceptance_eligible before after deltas",
    )
    images, texts = spec["images"], spec["texts"]
    # Для двух штатных выходов CLIP сравниваем исходные логиты, не косинусы.
    # Тип сравнения задаёт независимый план, никогда не проверяемый результат.
    logits = (
        spec["before"][0] in ("logits_image", "logits_text")
        and spec["after"][0] == "manual_logits"
        and spec["before"][1:] == spec["after"][1:]
        and (spec["atol"], spec["rtol"]) == (1e-4, 1e-3)
    )
    matrices = result["scores"]
    _require(type(matrices) is list and len(matrices) == 2, "первичные ответы")
    for mat in matrices:
        _require(
            type(mat) is list
            and len(mat) == len(images)
            and all(
                type(row) is list
                and len(row) == len(texts)
                and all(
                    type(x) is float and math.isfinite(x) and (logits or abs(x) <= 1 + _COS_TOL)
                    for x in row
                )
                for row in mat
            ),
            "форма или диапазон косинусов",
        )
    for mode in ("before", "after"):
        _same(result[mode], spec[mode], "режим сравнения")
    left, right = matrices
    differences = [
        (abs(a - right[i][j]), [i, j], abs(a))
        for i, row in enumerate(left)
        for j, a in enumerate(row)
    ]
    maximum, at, _ = max(differences, key=lambda item: item[0])
    _same([result["max"], result["at"]], [maximum, at], "максимум")
    numeric = all(d <= spec["atol"] + spec["rtol"] * ref for d, _, ref in differences)
    _require(result["numeric_ok"] is numeric, "numeric_ok")
    _fields(result["ranks"], "image text")
    pairs = []
    for axis, queries, ids in (("image", images, texts), ("text", texts, images)):
        ranks = result["ranks"][axis]
        _require(type(ranks) is dict and ranks.keys() == set(queries), "запросы")
        for index, q in enumerate(queries):
            item = ranks[q]
            _fields(item, "orders min_gaps")
            orders = item["orders"]
            _require(type(orders) is list and len(orders) == 2, "ранги")
            rows = []
            gaps = []
            for mat, order in zip(matrices, orders, strict=True):
                values = mat[index] if axis == "image" else [row[index] for row in mat]
                scores = dict(zip(ids, values, strict=True))
                rows.append(scores)
                _require(
                    type(order) is list and order == sorted(ids, key=lambda x: (-scores[x], x)),
                    "порядок ID",
                )
                gaps.append(
                    min(
                        (scores[a] - scores[b] for a, b in zip(order, order[1:], strict=False)),
                        default=None,
                    )
                )
            _same(item["min_gaps"], gaps, "разрывы")
            if orders[0] == orders[1]:
                continue
            positions = [{k: n for n, k in enumerate(order, 1)} for order in orders]
            for j, a in enumerate(orders[0]):
                for b in orders[0][j + 1 :]:
                    if positions[1][a] > positions[1][b]:
                        pairs.append(
                            dict(
                                axis=axis,
                                query=q,
                                ids=[a, b],
                                scores=[[r[a], r[b]] for r in rows],
                                positions=[[p[a], p[b]] for p in positions],
                                gaps=[abs(r[a] - r[b]) for r in rows],
                                before=result["before"],
                                after=result["after"],
                            )
                        )
    _same(result["inversions"], pairs, "инверсии")
    _require(
        result["rank_match"] is (not pairs)
        and result["has_inversions"] is bool(pairs)
        and result["acceptance_eligible"] is (numeric and not pairs),
        "допуск",
    )
    deltas = result["deltas"]
    _require(type(deltas) is dict and deltas.keys() == spec["shapes"].keys(), "дельты")
    for key, shape in spec["shapes"].items():
        value = deltas[key]
        _fields(value, "max at numeric_ok")
        _require(
            _number(value["max"])
            and type(value["at"]) is list
            and len(value["at"]) == 2
            and all(_int(i) and i < n for i, n in zip(value["at"], shape, strict=True)),
            "максимум и координаты дельты",
        )
        if key in spec["limits"]:
            ok = value["max"] <= spec["limits"][key]
            _require(value["numeric_ok"] is ok, "порог")
            numeric &= ok
        else:
            _require(value["numeric_ok"] is None, "диагностика без порога")
    return bool(pairs), not numeric


def _set_checks(doc: dict, checks: dict) -> None:
    _require(doc["checks"] is None and doc["phase"] == "checks", "фаза или повтор проверок")
    snapshot = json.loads(canonical(checks))
    if doc["effective"]["scope"] == "pilot":
        _require(
            type(snapshot) is dict and snapshot.get("parameters_after") is None,
            "итоговый SHA только после серии D09",
        )
    doc["checks"] = snapshot


def _checks(doc: dict, *, complete: bool) -> list[str]:
    checks = doc["checks"]
    if checks is None and not complete:
        return []
    _fields(checks, "parameters_before parameters_after comparisons batches access")
    plan = doc["effective"]
    expected, actual = plan["comparisons"], checks["comparisons"]
    _require(type(actual) is dict and actual.keys() <= expected.keys(), "сравнения")
    violations = set()
    for name, value in actual.items():
        rank, numeric = _scores(expected[name], value)
        if rank:
            violations.add("rank_mismatch")
        if numeric:
            violations.add("numeric_mismatch")
    before, after = checks["parameters_before"], checks["parameters_after"]
    _require(_hex(before) and (after is None or _hex(after)), "хеши параметров")
    if after is not None and before != after:
        violations.add("parameter_mismatch")
    inputs = doc["inputs"]
    batches = checks["batches"]
    _require(type(batches) is dict and batches.keys() <= {"ids", "tail_ids"}, "пакеты")
    for key, parts in batches.items():
        size = plan["batch_size"]
        ids = inputs[key]
        _same(parts, [ids[k : k + size] for k in range(0, len(ids), size)], "порядок пакетов")
    allowed = (
        ["verified_part", "splits/train.csv", "images/train.npy"]
        if plan["scope"] == "pilot"
        else []
    )
    access = checks["access"]
    _require(type(access) is list and all(x in allowed for x in access), "доступ")
    if complete:
        _require(
            (after is not None or (plan["scope"] == "pilot" and doc["status"] == "running"))
            and actual.keys() == expected.keys()
            and set(access) == set(allowed)
            and batches.keys() == ({"ids", "tail_ids"} if allowed else {"ids"}),
            "полнота проверок",
        )
    return sorted(violations, key=lambda x: (x != "rank_mismatch", x))


def _repeat(plan: dict, row: dict, index: int) -> None:
    _fields(
        row,
        "operation number phase device units batch_size cache duration_ns speed status "
        "ram_baseline ram_final ram_max_observed ram_delta ram_samples ram_intervals_ns "
        "ram_internal_count ram_largest_gap_ns ram_boundaries_only ram_errors "
        "allocated reserved peak_allocated peak_reserved build encoded_rows run_sha256",
    )
    # Порядок задаётся operations, независимо от сортировки ключей JSON.
    slots = [(op, k) for op in plan["operations"] for k in range(1, plan["repeats"][op] + 1)]
    _require(index < len(slots), "лишний повтор")
    op, n = slots[index]
    build = op == "gallery_build"
    units = {"image_batch": plan["batch_size"], "texts": 3, "gallery_build": plan["count"]}[op]
    _same(
        [
            row[k]
            for k in (
                "operation",
                "number",
                "phase",
                "device",
                "units",
                "batch_size",
                "build",
            )
        ],
        [
            op,
            n,
            "measurement",
            plan["device"],
            units,
            plan["batch_size"],
            n if build else None,
        ],
        "условия повтора",
    )
    _require(row["cache"] == ("fresh" if build else "ram"), "кэш")
    encoded = row["encoded_rows"]
    if build and row["status"] == "failed":
        _require(encoded is None or (_int(encoded) and encoded <= units), "строки при сбое")
    else:
        _same(encoded, units if build else None, "закодированные строки")
    if build and row["status"] == "completed":
        _require(_hex(row["run_sha256"]), "квитанция повтора")
    else:
        _require(row["run_sha256"] is None, "лишняя квитанция")
    duration = row["duration_ns"]
    samples = row["ram_samples"]
    _require(type(samples) is list and type(row["ram_errors"]) is list, "RAM")
    for s in samples:
        _fields(s, "offset_ns bytes kind")
        _require(
            type(s["offset_ns"]) is int
            and _int(s["bytes"])
            and s["kind"] in ("baseline", "internal", "final"),
            "отсчёт",
        )
    for error in row["ram_errors"]:
        _fields(error, "offset_ns kind code")
        _require(
            type(error["offset_ns"]) is int
            and error["kind"] in ("baseline", "internal", "final")
            and _int(error["code"]),
            "ошибка RAM",
        )
    # Один распределитель, единое окно пиков после сброса. Для сбоя возможны пропуски.
    for low, high in (
        ("allocated", "reserved"),
        ("peak_allocated", "peak_reserved"),
        ("allocated", "peak_allocated"),
        ("reserved", "peak_reserved"),
    ):
        a, b = row[low], row[high]
        if row["status"] == "failed" and (a is None or b is None):
            continue
        _require(_int(a) and _int(b, a), "VRAM")
    if row["status"] == "failed":
        for key in (
            "duration_ns",
            "ram_baseline",
            "ram_final",
            "ram_max_observed",
            "ram_delta",
            "ram_internal_count",
            "ram_largest_gap_ns",
            "allocated",
            "reserved",
            "peak_allocated",
            "peak_reserved",
        ):
            _require(row[key] is None or _int(row[key]), key)
        _require(
            row["speed"] is None
            and (row["ram_boundaries_only"] is None or type(row["ram_boundaries_only"]) is bool)
            and (
                row["ram_intervals_ns"] is None
                or (
                    type(row["ram_intervals_ns"]) is list
                    and all(map(_int, row["ram_intervals_ns"]))
                )
            ),
            "сбой",
        )
        return
    _require(
        row["status"] == "completed"
        and not row["ram_errors"]
        and _int(duration, 1)
        and _number(row["speed"])
        and row["speed"] == units * 10**9 / duration,
        "измерение",
    )
    _require(
        len(samples) >= 2
        and samples[0]["offset_ns"] <= 0
        and samples[-1]["offset_ns"] >= duration
        and samples[0]["kind"] == "baseline"
        and samples[-1]["kind"] == "final"
        and all(s["kind"] == "internal" and 0 < s["offset_ns"] < duration for s in samples[1:-1]),
        "границы",
    )
    gaps = [b["offset_ns"] - a["offset_ns"] for a, b in zip(samples, samples[1:], strict=False)]
    peak = max(s["bytes"] for s in samples)
    base = samples[0]["bytes"]
    _require(min(gaps) > 0, "метки RAM")
    _same(
        [
            row["ram_" + k]
            for k in (
                "baseline",
                "final",
                "max_observed",
                "delta",
                "intervals_ns",
                "internal_count",
                "largest_gap_ns",
                "boundaries_only",
            )
        ],
        [
            base,
            samples[-1]["bytes"],
            peak,
            peak - base,
            gaps,
            len(samples) - 2,
            max(gaps),
            len(samples) == 2,
        ],
        "RAM",
    )


def _repeat_series(doc: dict, *, complete: bool) -> None:
    plan, rows = doc["effective"], doc["repeats"]
    _require(type(rows) is list, "повторы")
    for index, row in enumerate(rows):
        _repeat(plan, row, index)
        if row["status"] == "failed":
            _require(not complete and index == len(rows) - 1, "неудачный повтор")
    if complete:
        _require(len(rows) == sum(plan["repeats"].values()), "неполный набор D09")


def _measurements(doc: dict) -> None:
    _repeat_series(doc, complete=True)
    plan, rows = doc["effective"], doc["repeats"]
    summary = doc["summary"]
    _require(type(summary) is dict and summary.keys() == plan["repeats"].keys(), "сводка")
    for op, values in summary.items():
        _fields(
            values,
            "median_ns mean_ns min_ns max_ns std_ns median_speed ram_max_observed "
            "peak_allocated peak_reserved",
        )
        _require(all(map(_number, values.values())), "агрегаты")
        group = [r for r in rows if r["operation"] == op]
        for k in ("ram_max_observed", "peak_allocated", "peak_reserved"):
            _same(values[k], max(r[k] for r in group), k)
        times = [r["duration_ns"] for r in group]
        _same([values["min_ns"], values["max_ns"]], [min(times), max(times)], "диапазон")
        expected = dict(
            median_ns=statistics.median(times),
            mean_ns=statistics.mean(times),
            std_ns=statistics.pstdev(times),
            median_speed=statistics.median(r["speed"] for r in group),
        )
        _require(
            all(math.isclose(values[k], v, rel_tol=1e-12) for k, v in expected.items()),
            "сводка D09",
        )


_REASONS = {
    "unexpected": (1, "Непредвиденная ошибка"),
    "configuration": (2, "Недопустимая конфигурация"),
    "input": (3, "Нарушена доступность, совместимость или целостность входа"),
    "ram": (4, "Недостаточно RAM"),
    "cuda_oom": (4, "Недостаточно памяти CUDA"),
    "disk": (4, "Недостаточно места на диске"),
    "compute": (4, "Ошибка устройства или вычислений"),
    "timeout": (4, "Недостаточно времени"),
    "measurement": (5, "Ошибка измерения"),
    "write": (5, "Ошибка записи результата"),
    "rank_mismatch": (5, "Изменился порядок кандидатов"),
    "numeric_mismatch": (5, "Превышен численный допуск"),
    "parameter_mismatch": (5, "Изменились параметры модели"),
    "interrupt": (130, "Запуск прерван"),
}


def _chain(exc: BaseException, stop: BaseException | None = None) -> list[BaseException]:
    chain = []
    while exc is not None and all(exc is not e for e in chain):
        chain.append(exc)
        if exc.__cause__ is None and exc.__context__ is stop:
            break
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return chain


def _reason(exc: BaseException, phase: str, *, stop: BaseException | None = None) -> str:
    chain = _chain(exc, stop)
    if any(isinstance(e, KeyboardInterrupt) for e in chain):
        return "interrupt"
    for e in reversed(chain):
        if any(
            c.__module__ in ("torch", "torch.cuda", "torch._C")
            and c.__name__ in ("OutOfMemoryError", "_OutOfMemoryError")
            for c in type(e).__mro__
        ):
            return "cuda_oom"
        win = getattr(e, "winerror", None)
        if isinstance(e, MemoryError) or (
            isinstance(e, OSError) and (e.errno == errno.ENOMEM or win in (8, 14, 1450, 1455))
        ):
            return "ram"
        if isinstance(e, OSError) and (
            e.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", 122)) or win in (39, 112, 1295)
        ):
            return "disk"
        if isinstance(e, TimeoutError):
            return "timeout"
    if any(isinstance(e, OSError) and getattr(e, "_report_write", False) for e in chain):
        return "write"
    diagnostic = getattr(exc, "report_diagnostic", None)
    if (
        isinstance(diagnostic, dict)
        and diagnostic.get("reason") == "parameter_mismatch"
        and getattr(exc, "report_secondary", None)
    ):
        return "parameter_mismatch"
    if any(isinstance(e, ProfileError) for e in chain):
        return "configuration"
    if phase == "config" and any(isinstance(e, OSError) for e in chain):
        return "input"
    if any(
        isinstance(e, (CorruptVersion, IncompatibleVersion, UnconfirmedOrigin, DatasetError))
        for e in chain
    ):
        return "input"
    if phase in ("config", "arguments"):
        return "configuration"
    if phase in ("verify", "preflight", "input") or isinstance(exc, ReportError):
        return "input"
    if phase in ("publish", "write") or isinstance(exc, StoreError):
        return "write"
    if phase in ("model", "compute", "checks"):
        return "compute"
    if phase == "measure":
        return "measurement"
    return "unexpected"


def classify_error(exc: BaseException, phase: str) -> int:
    """Код для вызывающей стороны. Не импортирует Torch и не опрашивает CUDA."""
    return _REASONS[_reason(exc, phase)][0]


@dataclass(frozen=True, slots=True)
class Run:
    plan: RunPlan
    run_id: str
    _raw: bytes = field(repr=False)
    warnings: tuple[str, ...] = ()

    @property
    def report(self) -> dict:
        return json.loads(self._raw)

    @property
    def path(self) -> Path:
        check_run(self.run_id, 0)
        return self.plan.root / "runs" / self.run_id / "report.json"

    def producer(self, build: int) -> Producer:
        doc = self.report
        _require(doc["status"] == "running", "завершённая попытка")
        return Producer(self.run_id, build, doc["started_utc"], doc["code"]["revision"])


def _path(plan: RunPlan, uid: str) -> Path:
    check_run(uid, 0)
    return storage._directory(plan.root, "runs", uid) / "report.json"


def _read(plan: RunPlan, uid: str) -> bytes:
    path = _path(plan, uid)
    info = path.lstat()
    _require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == 1
        and not path.is_symlink()
        and not path.is_junction()
        and info.st_dev == path.parent.stat().st_dev,
        "файл отчёта",
    )
    return path.read_bytes()


@contextmanager
def _writing_report() -> Iterator[None]:
    """Сохранить тип и системные коды исходной ошибки независимо от фазы запуска."""
    try:
        yield
    except OSError as exc:
        exc._report_write = True
        raise


def _own_lock(run: Run, lock: Path, owner: os.stat_result) -> None:
    _path(run.plan, run.run_id)
    info = lock.lstat()
    _require(
        stat.S_ISDIR(info.st_mode)
        and not lock.is_junction()
        and not lock.is_symlink()
        and os.path.samestat(owner, info),
        "подмена блокировки",
    )


def _note_snapshot(exc: BaseException, run: Run, status: str) -> None:
    """Свидетельство о байтах для CLI. Само по себе не даёт допуска."""
    relative = run.path.relative_to(run.plan.root).as_posix()
    exc.report_status = None
    try:
        if _read(run.plan, run.run_id) == run._raw:
            exc.report_status = status
    except Exception as check:
        exc.add_note(f"Повторное чтение — {_reason(check, 'verify')}.")
    if exc.report_status is None:
        exc.add_note(f"Запрошенный снимок не подтверждён ({relative}).")
    else:
        exc.add_note(f"На диске точный снимок {status} ({relative}).")
        if status == "running":
            exc.add_note("Завершение не подтверждено. Продолжение записи остановлено.")


def _save(
    plan: RunPlan,
    doc: dict,
    previous: bytes | None,
    *,
    authors: Mapping[str, RunPlan] | None = None,
) -> Run:
    uid = doc["run_id"]
    path = _path(plan, uid)
    raw = canonical(doc) + b"\n"
    run = Run(plan, uid, raw)
    status = doc["status"]
    lock = path.parent / ".writing"
    relative = lock.relative_to(plan.root).as_posix()
    # При вызове из except исходный сбой не является причиной ошибки rmdir.
    ambient = sys.exception()
    with _writing_report():
        lock.mkdir()
        owner = lock.lstat()
    replacing = False
    try:
        if previous is not None:
            current = _read(plan, uid)
            _require(
                current == previous and json.loads(current)["status"] == "running",
                "устаревшая запись",
            )
        elif os.path.lexists(path):
            raise FileExistsError("Отчёт уже существует")
        with _writing_report():
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            _own_lock(run, lock, owner)
            replacing = True
            os.replace(stream.name, path)
    except BaseException as primary:
        try:
            _own_lock(run, lock, owner)
            lock.rmdir()
        except KeyboardInterrupt as interrupt:
            interrupt.add_note(f"До прерывания очистки {relative} — {_error_type(primary)}.")
            if replacing and raw != previous:
                _note_snapshot(interrupt, run, status)
            raise
        except Exception as cleanup:
            primary.add_note(f"Не снята блокировка {relative} ({_error_type(cleanup)}).")
        if replacing and raw != previous:
            _note_snapshot(primary, run, status)
        raise

    # Снимок заменён. Отсюда нельзя инициировать повторную запись.
    try:
        _own_lock(run, lock, owner)
        try:
            with _writing_report():
                lock.rmdir()
        except OSError as cleanup:
            if status == "running" or _reason(cleanup, "write", stop=ambient) != "write":
                cleanup.add_note(f"Ошибка очистки {relative}.")
                raise
            run = Run(plan, uid, raw, (f"Не удалось удалить блокировку {relative}.",))
        if status == "completed":
            confirmed = read_completed(plan, uid, authors=authors)
            _require(confirmed._raw == raw, "подмена завершённого снимка")
        elif status != "running":
            _require(_read(plan, uid) == raw, "подмена снимка отказа")
    except (Exception, KeyboardInterrupt) as exc:
        _note_snapshot(exc, run, status)
        for warning in run.warnings:
            exc.add_note(warning)
        raise
    return run


def begin_run(plan: RunPlan, *, retry_of: str | None = None) -> Run:
    """Эксклюзивно зарезервировать UUID. Повтор не наследует состояние."""
    if retry_of is not None:
        check_run(retry_of, 0)
    uid = str(uuid4())
    check_run(uid, 0)
    _require(uid != retry_of, "retry_of")
    with _writing_report():
        parent = storage._directory(plan.root, "runs", create=True)
        (parent / uid).mkdir()
    doc = dict(
        json.loads(plan._static),
        run_id=uid,
        retry_of=retry_of,
        status="running",
        phase="preflight",
        started_utc=_utc(),
        finished_utc=None,
        checks=None,
        features=[],
        files=[],
        repeats=[],
        summary=None,
        limitations=[],
        error=None,
        review_required=False,
    )
    return _save(plan, doc, None)


def checkpoint(run: Run, phase: Phase, *, checks: dict | None = None) -> Run:
    """Сохранить фазу и первый снимок результатов проверок."""
    doc = run.report
    _require(
        doc["status"] == "running"
        and phase in _PHASES
        and _PHASES.index(phase) >= _PHASES.index(doc["phase"]),
        "фаза",
    )
    doc["phase"] = phase
    if checks is not None:
        _set_checks(doc, checks)
    if _checks(doc, complete=phase in ("measure", "publish", "verify")):
        # Не оставляем зафиксированную инверсию в состоянии running.
        if run.report["phase"] != "checks":
            run = checkpoint(run, "checks")
        return finish_run(run, checks=checks)
    return _save(run.plan, doc, run._raw)


def record_repeat(run: Run, repeat: dict, *, output: FeatureRef | None = None) -> Run:
    doc = run.report
    _require(doc["status"] == "running" and doc["phase"] == "measure", "фаза измерения")
    row = json.loads(canonical(repeat))
    _require(type(row) is dict and "run_sha256" not in row, "поля повтора")
    row["run_sha256"] = None
    if output is not None:
        _require(
            row.get("status") == "completed"
            and row.get("operation") == "gallery_build"
            and isinstance(output, FeatureRef)
            and output.build == row.get("number"),
            "квитанция и номер построения",
        )
        storage._check_candidate(run.plan.images, output, run.producer(output.build))
        row["run_sha256"] = output.run_sha256
        doc["features"].append(dict(asdict(output), role="created"))
        doc["files"].extend(_files(run.plan.root, run.plan.images, output))
    doc["repeats"].append(row)
    _repeat_series(doc, complete=False)
    return _save(run.plan, doc, run._raw)


def _error_type(exc: BaseException | None) -> str:
    if exc is None:
        return "criterion"
    for known in (
        KeyboardInterrupt,
        MemoryError,
        TimeoutError,
        OSError,
        StoreError,
        ReportError,
        DatasetError,
        ValueError,
        RuntimeError,
    ):
        if isinstance(exc, known):
            return known.__name__
    return "exception"


def _diagnostic(
    run: Run, phase: str, reason: str, violations: list[str], exc: BaseException | None
) -> dict:
    code, message = _REASONS[reason]
    context = dict(
        batch=None,
        staging=None,
        destination=None,
        publication_phase=None,
        build=None,
        modality=None,
    )
    if exc is not None:
        for cause in _chain(exc):
            state = getattr(cause, "publication", None)
            if not isinstance(state, storage._Publication) or state.run_id != run.run_id:
                continue
            if (state.plan, state.build) not in run.plan.slots():
                continue
            if state.phase not in (
                "reserve",
                "write",
                "validate",
                "rename",
                "collision",
                "cleanup",
            ):
                continue
            context.update(
                batch=state.batch if _int(state.batch, 1) else None,
                publication_phase=state.phase,
                build=state.build,
                modality=state.plan.modality,
            )
            root = state.plan.root
            area = storage._area(state.plan.scope, state.plan.modality, state.run_id, state.build)
            for key, path, parent, size in (
                ("staging", state.staging, root / "staging", 32),
                ("destination", state.destination, root.joinpath(*area), 64),
            ):
                if isinstance(path, Path) and path.parent == parent and _hex(path.name, size):
                    context[key] = path.relative_to(run.plan.root).as_posix()
            break
    return dict(
        code=code,
        phase=phase,
        reason=reason,
        message=message,
        violations=violations,
        type=_error_type(exc),
        **context,
    )


_MEASUREMENT_STAGES = frozenset(
    "prepare thread cuda baseline t0 operation synchronize t1 final internal clock worker "
    "stop start wait join peak_allocated peak_reserved output validation".split()
)


def _failed_measurement(
    run: Run, doc: dict, detail: Failure | None, published: FeatureRef | None
) -> dict:
    """Дополнить только отказ. Некорректные показания не становятся повтором D09."""
    rows = doc["repeats"]
    last = rows[-1] if rows and rows[-1]["status"] == "failed" else None
    info = {}
    if detail is not None and detail.partial.policy.attempt != run.run_id:
        info["rejected_partial"] = {"reason": "other_attempt"}
    elif detail is not None:
        partial = detail.partial
        info["issues"] = [
            dict(
                stage=i.stage if i.stage in _MEASUREMENT_STAGES else "unknown",
                type=_error_type(i.error),
                reason=_reason(i.error, "measure"),
            )
            for i in detail.issues
        ]
        try:
            _require(partial.failed, "статус D09")
            row = partial.row() | {"run_sha256": None}
            if last is None:
                _repeat(doc["effective"], row, len(rows))
                rows.append(row)
                last = row
            else:
                _same(row, last, "частичный повтор")
        except (ValueError, TypeError, OverflowError) as exc:
            info["rejected_partial"] = dict(
                type=_error_type(exc),
                readings={
                    k: v
                    for k, v in dict(
                        asdict(partial.vram),
                        encoded_rows=partial.encoded_rows,
                        duration_ns=partial.duration_ns,
                    ).items()
                    if _int(v)
                },
            )
    if published is not None:
        # После сбоя в самом измерителе результат операции хранит вызывающая сторона.
        repeats = doc["effective"]["repeats"]
        build = len(rows) - int(last is not None) - repeats["image_batch"] - repeats["texts"] + 1
        ambient = sys.exception()
        try:
            _require(
                isinstance(published, FeatureRef)
                and 1 <= build <= repeats["gallery_build"]
                and published.build == build,
                "публикация при сбое",
            )
            storage._check_candidate(run.plan.images, published, run.producer(published.build))
        except (OSError, ValueError, MemoryError) as exc:
            info["publication_error"] = _reason(exc, "verify", stop=ambient)
        else:
            info["published"] = asdict(published)
    return info


def finish_run(
    run: Run,
    *,
    checks: dict | None = None,
    parameters_after: str | None = None,
    refs: Sequence[FeatureRef] = (),
    summary: dict | None = None,
    limitations: Sequence[str] = (),
    failure: BaseException | None = None,
    published: FeatureRef | None = None,
    authors: Mapping[str, RunPlan] | None = None,
) -> Run:
    """Завершить попытку. Для пилота parameters_after поступает из verify после серии D09."""
    doc = run.report
    _require(doc["status"] == "running", "завершённая попытка")
    _require(
        published is None or (failure is not None and doc["phase"] == "measure" and run.plan.pilot),
        "диагностическая публикация",
    )
    if checks is not None:
        _set_checks(doc, checks)
    if parameters_after is not None:
        _require(
            run.plan.pilot and doc["phase"] == "verify" and _hex(parameters_after),
            "итоговый SHA пилота в verify",
        )
        _repeat_series(doc, complete=True)
        _require(doc["checks"]["parameters_after"] is None, "повтор итогового SHA")
        doc["checks"]["parameters_after"] = parameters_after
    violations = _checks(doc, complete=False)
    doc["limitations"] = list(limitations)
    _limitations(doc["limitations"])
    # При несовпадении SHA сохраняем также переданные выходы для разбора без допуска.
    output_errors: list[tuple[FeatureRef, BaseException]] = []
    preserve_outputs = parameters_after is not None and bool(refs)
    if failure is None and (not violations or preserve_outputs):
        _require(doc["phase"] == "verify", "нужна фаза verify")
        if run.plan.pilot:
            _require(parameters_after is not None, "отсутствует итоговый SHA пилота")
            _same(
                doc["features"],
                [dict(asdict(r), role="created") for r in refs[1:]],
                "результаты построений",
            )
        doc["features"] = [
            dict(asdict(r), role="created" if r.run_id == run.run_id else "reused") for r in refs
        ]
        doc["files"] = _outputs(
            run.plan,
            doc,
            authors or {},
            {run.run_id},
            errors=output_errors if run.plan.pilot else None,
        )
        if output_errors:
            # Проверку прерываем при нехватке ресурсов или KeyboardInterrupt.
            failure = output_errors[-1][1]
        else:
            doc["summary"] = summary
        if violations and doc["summary"] is not None:
            _measurements(doc)
    if failure is not None or violations:
        reason = _reason(failure, doc["phase"]) if failure is not None else violations[0]
        if violations and reason != "interrupt":
            reason = violations[0]
        doc.update(
            status="interrupted" if reason == "interrupt" else "failed",
            error=_diagnostic(run, doc["phase"], reason, violations, failure),
            review_required=bool(violations or output_errors),
        )
        if output_errors:
            doc["error"]["outputs"] = [
                dict(
                    modality=ref.modality,
                    build=ref.build,
                    run_sha256=ref.run_sha256,
                    reason=_reason(error, "verify"),
                    type=_error_type(error),
                )
                for ref, error in output_errors
            ]
        if failure is not None and doc["phase"] == "measure":
            detail = failure_of(failure)
            if detail is not None or published is not None:
                doc["error"]["measurement"] = _failed_measurement(run, doc, detail, published)
    else:
        doc["status"] = "completed"
    doc["finished_utc"] = _utc()
    _require(_time(doc["finished_utc"]) >= _time(doc["started_utc"]), "порядок времени")
    if doc["status"] == "completed":
        _completed(run.plan, run.run_id, doc)
    ambient = sys.exception()
    try:
        return _save(run.plan, doc, run._raw, authors=authors)
    except (Exception, KeyboardInterrupt) as secondary:
        if doc["error"] is None:
            raise
        if (
            isinstance(secondary, (ReportError, KeyboardInterrupt))
            or getattr(secondary, "report_status", None) is not None
        ):
            secondary.report_diagnostic = doc["error"]
            raise
        primary = failure if failure is not None else secondary
        primary.report_diagnostic = doc["error"]
        primary.report_secondary = _reason(secondary, "write", stop=ambient)
        primary.add_note(
            f"Итог не подтверждён ({doc['error']['reason']}). Запись — {primary.report_secondary}."
        )
        if primary is secondary:
            raise
        raise primary from primary.__cause__


def _limitations(values: list[str]) -> None:
    allowed = ("boundaries_only", "file_cache", "tail_not_applicable", "coverage", "resource_limit")
    _require(type(values) is list and all(x in allowed for x in values), "ограничения")


def _completed(plan: RunPlan, uid: str, doc: dict) -> None:
    static = json.loads(plan._static)
    _require(
        type(doc) is dict
        and doc.keys()
        == static.keys()
        | set(
            "run_id retry_of status phase started_utc finished_utc checks features files repeats "
            "summary limitations error review_required".split()
        ),
        "схема отчёта",
    )
    _same({k: doc[k] for k in static}, static, "независимый план")
    _require(fingerprint(doc["effective"]) == doc["config_sha256"], "H плана")
    _require(
        doc["run_id"] == uid
        and doc["status"] == "completed"
        and doc["phase"] == "verify"
        and doc["error"] is None
        and doc["review_required"] is False,
        "статус",
    )
    if doc["retry_of"] is not None:
        check_run(doc["retry_of"], 0)
        _require(doc["retry_of"] != uid, "retry_of")
    _require(_time(doc["finished_utc"]) >= _time(doc["started_utc"]), "время")
    _limitations(doc["limitations"])
    if plan.pilot:
        _require(
            ("tail_not_applicable" in doc["limitations"]) == (doc["effective"]["batch_size"] == 1),
            "ограничение B=1",
        )
    _require(not _checks(doc, complete=True), "критерии")
    _measurements(doc)
    if plan.pilot:
        _same(
            [r["run_sha256"] for r in doc["repeats"] if r["operation"] == "gallery_build"],
            [entry["run_sha256"] for entry in doc["features"][1:]],
            "квитанции D09",
        )


@dataclass(frozen=True, slots=True)
class Completed:
    run_id: str
    refs: tuple[FeatureRef, ...]
    _plan: RunPlan = field(repr=False)
    _authors: Mapping[str, RunPlan] = field(repr=False)
    _raw: bytes = field(repr=False)

    @property
    def report(self) -> dict:
        return json.loads(self._raw)

    def creator(self, ref: FeatureRef) -> CreatorReport:
        current = read_completed(self._plan, self.run_id, authors=self._authors)
        _require(current._raw == self._raw, "изменённый отчёт")
        return current._proof(ref)

    def _proof(self, ref: FeatureRef) -> CreatorReport:
        _require(ref.run_id == self.run_id and ref in self.refs, "нет created у автора")
        return CreatorReport(self.run_id, "completed", ref, "created")


def _load(plan: RunPlan, uid: str, authors: Mapping[str, RunPlan], seen: set[str]) -> Completed:
    _require(uid not in seen, "цикл авторов")
    raw = _read(plan, uid)
    doc = json.loads(raw)
    _require(canonical(doc) + b"\n" == raw, "канонический JSON")
    _completed(plan, uid, doc)
    files = _outputs(plan, doc, authors, seen | {uid})
    _same(doc["files"], files, "пути, размеры и SHA файлов")
    return Completed(uid, tuple(_ref(entry) for entry in doc["features"]), plan, dict(authors), raw)


def read_completed(
    plan: RunPlan, run_id: str, *, authors: Mapping[str, RunPlan] | None = None
) -> Completed:
    """Перечитать и проверить всю попытку и исходных авторов с диска."""
    try:
        return _load(plan, run_id, authors or {}, set())
    except ReportError:
        raise
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise ReportError("Невозможно подтвердить запуск") from exc


def _ref(entry: dict) -> FeatureRef:
    _require(type(entry) is dict and entry.get("role") in ("created", "reused"), "роль")
    return FeatureRef(**{k: v for k, v in entry.items() if k != "role"})


def _outputs(
    plan: RunPlan,
    doc: dict,
    authors: Mapping[str, RunPlan],
    seen: set[str],
    *,
    errors: list[tuple[FeatureRef, BaseException]] | None = None,
) -> list[dict]:
    uid = doc["run_id"]
    slots = plan.slots()
    entries = doc["features"]
    _require(type(entries) is list and len(entries) == len(slots), "состав версий")
    files = []
    verified = []
    confirmed = {}
    reused = {ref.modality: ref for ref in plan.reuse}
    for (feature, build), entry in zip(slots, entries, strict=True):
        ref = _ref(entry)
        _require(
            ref.modality == feature.modality
            and ref.scope == feature.scope
            and ref.compatibility_key == feature.compatibility_key,
            "модальность и K",
        )
        if feature.modality in reused:
            _require(
                entry["role"] == "reused" and ref.run_id != uid and ref == reused[ref.modality],
                "исходная ссылка",
            )
            author = authors.get(ref.run_id)
            _require(isinstance(author, RunPlan) and author.root == plan.root, "план автора")
            if ref.run_id not in confirmed:
                confirmed[ref.run_id] = _load(author, ref.run_id, authors, seen)
            proof = confirmed[ref.run_id]._proof(ref)
            with open_verified(ref, Expected(feature, proof)):
                pass
            files.extend(_files(plan.root, feature, ref))
            continue
        _require(
            entry["role"] == "created" and ref.run_id == uid and ref.build == build,
            "создатель и построение",
        )
        owner = Producer(uid, build, doc["started_utc"], doc["code"]["revision"])
        try:
            storage._check_candidate(feature, ref, owner)
            files.extend(_files(plan.root, feature, ref))
        except (OSError, ValueError, MemoryError, KeyboardInterrupt) as exc:
            # Только при завершении пилота. Читатель и проверка авторов всегда строгие.
            if errors is None:
                raise
            errors.append((ref, exc))
            if _reason(exc, "verify") != "input":
                break
        else:
            verified.append(entry)
    if errors:
        doc["features"] = verified
    return files


def _files(root: Path, feature: FeaturePlan, ref: FeatureRef) -> list[dict]:
    files = []
    parts = storage._area(ref.scope, ref.modality, ref.run_id, ref.build)
    directory = feature.root.joinpath(*parts, ref.feature_version)
    for name in ("embeddings.npy", feature.csv_name, "manifest.json", "run.json"):
        path = directory / name
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        files.append(
            dict(
                path=path.relative_to(root).as_posix(),
                bytes=path.stat().st_size,
                sha256=sha,
            )
        )
    return files
