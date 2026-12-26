"""D.2. Оркестрация технического пилота. Импорт CLIP только при исполнении."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np

from clip_lab.artifacts import runs
from clip_lab.datasets import ImageSample, iter_images
from clip_lab.datasets.base import canonical, fingerprint, require
from clip_lab.datasets.integrity import rgb_hash
from clip_lab.datasets.pilot_input import PilotMetadata
from clip_lab.datasets.storage import VerifiedPart, verify_train
from clip_lab.feature_store import (
    Expected,
    FeaturePlan,
    FeatureRef,
    IncompatibleVersion,
    open_verified,
    publish,
    storage,
)
from clip_lab.feature_store.identity import check_run

from . import measurements as meter
from .pilot_plan import CONTROLS, MODEL, PilotConfig, PilotPlan, inputs, plan_pilot, validate

if TYPE_CHECKING:
    from clip_lab.clip_encoder import ClipSession, EmbeddingBatch

__all__ = ["PilotConfig", "PilotPlan", "RunRef", "plan_pilot", "run_pilot", "verify_pilot"]


@dataclass(frozen=True)
class RunRef:
    """Передаётся во внешний контур только после завершения наблюдения."""

    run_id: str
    status: str
    code: int
    report_sha256: str
    vectors_sha256: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    encoding_estimate_ns: float | None = None


def _read(plan: PilotPlan, ref: RunRef) -> runs.Completed:
    if ref.status != "completed" or ref.code != 0 or len(ref.vectors_sha256) != 4:
        raise runs.ReportError("Нет подтверждения всех выходов")
    done = runs.read_completed(plan.run, ref.run_id)
    doc = done.report
    if (
        len(done.refs) != 4
        or len(doc["files"]) != 16
        or doc["retry_of"] != plan.retry_of
        or ref.encoding_estimate_ns
        != doc["summary"]["image_batch"]["median_ns"] * plan.encoding_batches
        or hashlib.sha256(canonical(doc) + b"\n").hexdigest() != ref.report_sha256
    ):
        raise runs.ReportError("Отчёт не совпал с внешним подтверждением")
    for (feature, build), output, digest in zip(
        plan.run.slots(), done.refs, ref.vectors_sha256, strict=True
    ):
        proof = done.creator(output)
        with open_verified(output, Expected(feature, proof)) as view:
            if (
                view.ids != feature.ids
                or view.ref != output
                or output.build != build
                or view.vectors.flags.writeable
                or view.vectors.mode != "r"
                or hashlib.sha256(view.vectors).hexdigest() != digest
            ):
                raise runs.ReportError("Не подтверждены строки построения")
        if build == 0:
            # Те же технические строки и рецепт, но читатель области science.
            meta = json.loads(feature._metadata)
            science = FeaturePlan(
                feature.root, "science", "texts", feature.records, meta["source"], meta["recipe"]
            )
            try:
                with open_verified(output, Expected(science, proof)):
                    raise runs.ReportError("Научный читатель принял pilot")
            except IncompatibleVersion:
                pass
    plan.trace.check()
    return done


def verify_pilot(plan: PilotPlan, ref: RunRef) -> runs.Completed:
    """Повторная сверка без CLIP, CUDA, новых UUID и прохода по пикселям."""
    validate(plan)
    check_run(ref.run_id, 0)
    plan.trace.outputs(ref.run_id)
    meta, _ = inputs(plan.trace)
    require(meta.profile == plan.profile, "Профиль изменён")
    return _read(plan, ref)


def _stream(plan: PilotPlan, meta: PilotMetadata) -> Iterator[ImageSample]:
    before = plan.trace.check()
    verified = verify_train(meta)
    ids = plan.run.images.ids
    require(
        verified.metadata is meta and verified.ids == ids and verified.tail_ids == ids[:-1],
        "Префиксы train не соответствуют плану",
    )
    plan.trace.observed(before, "splits/train.csv", "images/train.npy", "mmap")
    return _samples(plan, meta, verified)


def _samples(plan: PilotPlan, meta: PilotMetadata, verified: VerifiedPart) -> Iterator[ImageSample]:
    with closing(iter_images(meta.directory, "train", verified_part=verified)) as source:
        for sample, (key, digest) in zip(source, plan.run.images.records, strict=True):
            require(
                sample.sample_id == key and rgb_hash(sample.image) == digest, "Строка train и P2-07"
            )
            yield sample


def _open(meta: PilotMetadata, device: str) -> ClipSession:
    from clip_lab.clip_encoder import ModelSpec, open_encoder

    spec = ModelSpec.pinned()
    require(fingerprint(asdict(spec)) == MODEL, "Закрепление модели")
    return open_encoder(spec, meta.root / ".cache/huggingface" / spec.revision, device)


@contextmanager
def _session(meta: PilotMetadata, device: str) -> Iterator[ClipSession]:
    session = _open(meta, device)
    primary = None
    try:
        yield session
    except (Exception, KeyboardInterrupt) as exc:
        primary = exc
        raise
    finally:
        try:
            session.close()
            if session.final_hash != session.initial_hash:
                raise RuntimeError("Итоговый SHA сессии")
        except (Exception, KeyboardInterrupt) as secondary:
            if primary is None or (
                isinstance(secondary, KeyboardInterrupt)
                and not isinstance(primary, KeyboardInterrupt)
            ):
                raise
            primary.add_note(f"Дополнительно отказ закрытия {device} — {type(secondary).__name__}")


def _checked(batch: EmbeddingBatch, ids: tuple) -> EmbeddingBatch:
    values = batch.vectors
    if (
        batch.ids != ids
        or not isinstance(values, np.ndarray)
        or values.dtype != np.float32
        or values.shape != (len(ids), 512)
        or not values.flags.c_contiguous
        or not np.isfinite(values).all()
        or np.any(np.abs(np.linalg.norm(values, axis=1) - 1) > 1e-5)
    ):
        raise ValueError("ID, форма или норма выхода CLIP")
    return batch


@dataclass
class _Attempt:
    plan: PilotPlan
    run: runs.Run
    refs: list[FeatureRef] = field(default_factory=list)
    hashes: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    pending: FeatureRef | None = None
    after: str | None = None
    limitations: list[str] = field(default_factory=lambda: ["file_cache", "coverage"])

    def _build(
        self, session: ClipSession, meta: PilotMetadata, producer: storage.Producer
    ) -> meter.BuildResult:
        count = 0
        data = hashlib.sha256()
        feature = self.plan.run.images
        b = self.plan.batch_size

        def checked_batches(source):
            nonlocal count
            batches = session.iter_image_batches(source, b)
            with closing(batches):
                for batch, ids in zip(batches, batched(feature.ids, b), strict=True):
                    _checked(batch, ids)
                    count += len(batch.ids)
                    data.update(batch.vectors)
                    yield batch

        try:
            with closing(_stream(self.plan, meta)) as source:
                # Полная проверка каждого входа начинается внутри измеряемого вызова.
                with closing(checked_batches(source)) as batches:
                    self.pending = publish(feature, batches, producer)
            self.hashes.append(data.hexdigest())
            return meter.BuildResult(self.pending, count)
        except (Exception, KeyboardInterrupt) as exc:
            exc._gallery_encoded_rows = count
            raise

    def _series(self, session: ClipSession, meta: PilotMetadata, items: tuple, op: str) -> None:
        b = self.plan.batch_size
        key = self.run.report["config_sha256"]
        repeats = []
        gallery = op == "gallery_build"
        if not gallery:
            ids = self.plan.run.images.ids[:b] if op == "image_batch" else self.plan.run.texts.ids
            encode = session.encode_images if op == "image_batch" else session.encode_texts

            def operation(batch):
                return _checked(encode(batch), ids)

            def check_inputs():
                if op == "image_batch":
                    actual = tuple((s.sample_id, rgb_hash(s.image)) for s in items)
                    require(actual == self.plan.run.images.records[:b], "Пакет RGB изменён")
                elif tuple((s.text_id, s.text) for s in items) != CONTROLS:
                    raise ValueError("Изменены контрольные строки")

            check_inputs()
            for i in range(1, 6):
                meter.measure(
                    operation, items, meter.Policy(op, self.run.run_id, key, b, 0, i, "warmup")
                )
                self.plan.trace.check()
                check_inputs()
        for i in range(1, 4 if gallery else 11):
            policy = meter.Policy(op, self.run.run_id, key, b, 0, i)
            if gallery:
                producer = self.run.producer(i)
                measurement = meter.measure(
                    lambda p: self._build(session, meta, p), producer, policy
                )
                if self.pending is None or measurement.result.output != self.pending:
                    raise ValueError("Не подтверждена публикация")
            else:
                measurement = meter.measure(operation, items, policy)
                check_inputs()
            repeat = measurement.repeat
            self.plan.trace.check()
            row = repeat.row()
            if row["ram_boundaries_only"] and "boundaries_only" not in self.limitations:
                self.limitations.append("boundaries_only")
            self.run = runs.record_repeat(self.run, row, output=self.pending)
            if gallery:
                output = self.pending
                self.pending = None
                self.refs.append(output)
                storage._check_candidate(
                    self.plan.run.images, output, producer, vectors_sha256=self.hashes[-1]
                )
            repeats.append(repeat)
            if op == "texts" and i == 10:
                owner = self.run.producer(0)
                self.hashes.append(hashlib.sha256(measurement.result.vectors).hexdigest())
                text = publish(self.plan.run.texts, (measurement.result,), owner)
                storage._check_candidate(
                    self.plan.run.texts, text, owner, vectors_sha256=self.hashes[0]
                )
                self.refs.append(text)
            del measurement
            self.plan.trace.check()
        self.summary[op] = meter.summarize(repeats)

    def perform(self) -> None:
        start = self.plan.trace.check()
        meta, _ = inputs(self.plan.trace)
        require(meta.profile == self.plan.profile, "Профиль изменён")
        with closing(_stream(self.plan, meta)) as source:
            train = tuple(ImageSample(s.sample_id, s.image.copy(order="C")) for s in source)
        require(len(train) == 128, "Неполный список train")
        self.run = runs.checkpoint(self.run, "model")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from clip_lab.clip_encoder import TextInput
        from clip_lab.clip_encoder.validation import parameter_hash

        from .pilot_checks import Diagnostics

        diagnostic = Diagnostics(self.plan)
        with _session(meta, "cpu") as cpu:
            before = cpu.initial_hash
            self.run = runs.checkpoint(self.run, "checks")
            diagnostic.evaluate(cpu, "cpu", train)
        self.plan.trace.check()
        with _session(meta, "cuda:0") as gpu:
            if gpu.initial_hash != before or parameter_hash(gpu._model) != before:
                raise RuntimeError("Разные параметры CPU и CUDA")
            diagnostic.evaluate(gpu, "cuda", train)
            if parameter_hash(gpu._model) != before:
                raise RuntimeError("Параметры изменились при диагностике")
            access = self.plan.trace.observed(
                start, "verified_part", "splits/train.csv", "images/train.npy"
            )
            self.run = runs.checkpoint(
                self.run,
                "checks",
                checks=dict(
                    parameters_before=before,
                    parameters_after=None,
                    comparisons=diagnostic.results,
                    batches=diagnostic.batches,
                    access=access,
                ),
            )
            del diagnostic
            if self.run.report["status"] != "running":
                return
            self.run = runs.checkpoint(self.run, "measure")
            images = train[: self.plan.batch_size]
            del train
            texts = tuple(TextInput(*r) for r in CONTROLS)
            self._series(gpu, meta, images, "image_batch")
            self._series(gpu, meta, texts, "texts")
            _checked(gpu.encode_images(images), self.plan.run.images.ids[: self.plan.batch_size])
            del images
            self.plan.trace.check()
            self._series(gpu, meta, (), "gallery_build")
            if len(self.run.report["repeats"]) != 23 or len(self.refs) != 4:
                raise runs.ReportError("Неполная серия D09")
            self.run = runs.checkpoint(self.run, "verify")
            self.after = parameter_hash(gpu._model)
        if gpu.final_hash != self.after:
            raise RuntimeError("SHA при закрытии не совпал с итоговым")

    def finish(self, exc: BaseException | None = None) -> None:
        if self.plan.batch_size == 1:
            self.limitations.append("tail_not_applicable")
        self.run = runs.finish_run(
            self.run,
            parameters_after=self.after,
            refs=self.refs,
            summary=self.summary,
            limitations=self.limitations,
            failure=exc,
            published=self.pending,
        )

    def reference(self) -> RunRef:
        doc = self.run.report
        success = doc["status"] == "completed"
        estimate = (
            self.summary["image_batch"]["median_ns"] * self.plan.encoding_batches
            if success
            else None
        )
        ref = RunRef(
            self.run.run_id,
            doc["status"],
            0 if success else doc["error"]["code"],
            hashlib.sha256(canonical(doc) + b"\n").hexdigest(),
            tuple(self.hashes) if success else (),
            self.run.warnings,
            estimate,
        )
        if success:
            done = _read(self.plan, ref)
            if tuple(self.refs) != done.refs:
                raise runs.ReportError("Не совпадают ссылки после завершения")
        return ref


def run_pilot(plan: PilotPlan) -> RunRef:
    """Один UUID. Успех возвращаем только после освобождения модели и перечитывания."""
    validate(plan)
    plan.trace.outputs(None)
    attempt = _Attempt(plan, runs.begin_run(plan.run, retry_of=plan.retry_of))
    try:
        attempt.perform()
        plan.trace.check()
        if attempt.run.report["status"] == "running":
            attempt.finish()
    except (Exception, KeyboardInterrupt) as exc:
        if (
            attempt.run.report["status"] != "running"
            or getattr(exc, "report_status", None) is not None
            or hasattr(exc, "report_diagnostic")
        ):
            raise
        # Если close обнаружил уже измеренную смену SHA, менеджер сверяет и
        # остальные выходы (P3-17). Не превращать сбой закрытия в успех.
        if (
            attempt.after is not None
            and attempt.after != attempt.run.report["checks"]["parameters_before"]
            and not isinstance(exc, KeyboardInterrupt)
        ):
            attempt.finish()
            exc.add_note("Смена SHA подтверждена до закрытия.")
        else:
            attempt.finish(exc)
        exc.run_ref = attempt.reference()
        raise
    return attempt.reference()
