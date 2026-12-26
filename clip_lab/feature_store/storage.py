"""Потоковое хранилище признаков CLIP."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import stat
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self
from uuid import uuid4

import numpy as np

from clip_lab.datasets.base import canonical

from .identity import DIM, DTYPE, ROW_BYTES, FeaturePlan, FeatureRef, check_run

if TYPE_CHECKING:
    from clip_lab.clip_encoder import EmbeddingBatch


class StoreError(ValueError):
    """Ошибка хранилища. При сбое публикации известен последний путь staging."""

    staging: Path | None = None
    destination: Path | None = None


class CorruptVersion(StoreError):
    """Нарушена целостность версии."""


class IncompatibleVersion(StoreError):
    """План, закреплённая версия или поток несовместимы."""


class UnconfirmedOrigin(StoreError):
    """Нет подтверждения от успешного первоначального автора."""


@dataclass(frozen=True, slots=True)
class CreatorReport:
    run_id: str
    status: Literal["running", "failed", "interrupted", "completed"]
    ref: FeatureRef
    role: Literal["created", "reused"]


@dataclass(frozen=True, slots=True)
class Expected:
    plan: FeaturePlan
    report: CreatorReport | None


@dataclass(frozen=True, slots=True)
class Producer:
    run_id: str
    build: int
    created_utc: str
    code_revision: str
    lookup: Callable[[str], CreatorReport | None] | None = None

    def __post_init__(self) -> None:
        check_run(self.run_id, self.build)
        if type(self.code_revision) is not str or not re.fullmatch(
            "[0-9a-f]{40}", self.code_revision
        ):
            raise ValueError("Ожидается полный Git SHA")
        if type(self.created_utc) is not str or not re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|\+00:00)", self.created_utc
        ):
            raise ValueError("Ожидается дата и время UTC")
        datetime.fromisoformat(self.created_utc)

    def receipt(self, version: str) -> dict:
        return dict(
            schema_version=1,
            run_id=self.run_id,
            build=self.build,
            created_utc=self.created_utc,
            code_revision=self.code_revision,
            feature_version=version,
        )


@dataclass(frozen=True, slots=True)
class FeatureView:
    """Отображение только для чтения. После close не обращаться и к его срезам."""

    ref: FeatureRef
    ids: tuple[str, ...]
    _vectors: np.memmap = field(repr=False, compare=False)

    @property
    def vectors(self) -> np.memmap:
        if self._vectors._mmap.closed:
            raise StoreError("Отображение уже закрыто")
        return self._vectors

    def close(self) -> None:
        self._vectors._mmap.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _header(rows: int) -> bytes:
    stream = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        stream, dict(descr=DTYPE, fortran_order=False, shape=(rows, DIM))
    )
    return stream.getvalue()


def _csv_header(plan: FeaturePlan) -> bytes:
    if plan.modality == "images":
        return b"row_index,sample_id,content_sha256,row_sha256\n"
    return b"row_index,text_id,text,row_sha256\n"


def _csv_line(plan: FeaturePlan, i: int, data: bytes) -> bytes:
    line = io.StringIO(newline="")
    csv.writer(line, lineterminator="\n").writerow((i, *plan.records[i], plan.row_sha256(i, data)))
    return line.getvalue().encode("utf-8")


def _check_vector(row: np.ndarray, i: int, error: type[StoreError]) -> None:
    if not np.isfinite(row).all():
        raise error(f"Строка {i}, неконечные значения")
    with np.errstate(over="ignore"):
        norm = float(np.linalg.norm(row))
    if abs(norm - 1.0) > 1e-5:
        raise error(f"Строка {i}, неверная норма {norm}")


def _write_stream(directory: Path, plan: FeaturePlan, batches: Iterable[EmbeddingBatch]) -> None:
    start = 0
    with (
        (directory / "embeddings.npy").open("xb") as matrix,
        (directory / plan.csv_name).open("xb") as table,
    ):
        matrix.write(_header(len(plan.ids)))
        table.write(_csv_header(plan))
        for batch in batches:
            ids, vectors = batch.ids, batch.vectors
            if type(ids) is not tuple or not ids or any(type(key) is not str for key in ids):
                raise IncompatibleVersion(f"Неверные ID пакета со строки {start}")
            stop = start + len(ids)
            if plan.ids[start:stop] != ids:
                raise IncompatibleVersion(f"Неверный порядок или число ID со строки {start}")
            if (
                not isinstance(vectors, np.ndarray)
                or vectors.dtype != np.dtype(DTYPE)
                or vectors.shape != (len(ids), DIM)
                or not vectors.flags.c_contiguous
            ):
                raise IncompatibleVersion(f"Ожидается (N,512) FP32 C со строки {start}")
            for i, vector in enumerate(vectors, start):
                data = vector.tobytes()
                _check_vector(np.frombuffer(data, dtype=DTYPE), i, IncompatibleVersion)
                matrix.write(data)
                table.write(_csv_line(plan, i, data))
            start = stop
        if start != len(plan.ids):
            raise IncompatibleVersion(f"Ранний конец потока после {start} строк")


def _hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _manifest(directory: Path, plan: FeaturePlan) -> dict:
    return plan.manifest(
        {name: _hash(directory / name) for name in ("embeddings.npy", plan.csv_name)}
    )


def _write_candidate(
    directory: Path, plan: FeaturePlan, batches: Iterable[EmbeddingBatch], producer: Producer
) -> FeatureRef:
    _write_stream(directory, plan, batches)
    # Генератор пакетов передавал управление вызывающей стороне.
    _directory(plan.root, *directory.relative_to(plan.root).parts)
    _check_files(directory, {"embeddings.npy", plan.csv_name})
    manifest = _manifest(directory, plan)
    version = manifest["feature_version"]
    for name, obj in (("manifest.json", manifest), ("run.json", producer.receipt(version))):
        with (directory / name).open("xb") as stream:
            stream.write(canonical(obj) + b"\n")
    return FeatureRef(
        plan.scope,
        plan.modality,
        producer.run_id,
        producer.build,
        plan.compatibility_key,
        manifest["content_fingerprint"],
        version,
        _hash(directory / "manifest.json"),
        _hash(directory / "run.json"),
    )


def _check_files(directory: Path, files: set[str]) -> None:
    if {p.name for p in directory.iterdir()} != files:
        raise CorruptVersion("Неверный состав каталога версии")
    for name in files:
        path = directory / name
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_dev != directory.stat().st_dev
            or path.is_symlink()
            or path.is_junction()
        ):
            raise CorruptVersion(f"Недопустимый файл или ссылка {name}")


def _check_receipt(path: Path, ref: FeatureRef) -> None:
    if path.stat().st_size > 4096:
        raise CorruptVersion("Превышен размер run.json")
    raw = path.read_bytes()
    try:
        doc = json.loads(raw)
        author = Producer(doc["run_id"], doc["build"], doc["created_utc"], doc["code_revision"])
        expected = canonical(author.receipt(ref.feature_version)) + b"\n"
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise CorruptVersion("Ошибка полей run.json") from exc
    if raw != expected:
        raise CorruptVersion("Неверная схема или версия run.json")
    if (author.run_id, author.build) != (ref.run_id, ref.build) or hashlib.sha256(
        raw
    ).hexdigest() != ref.run_sha256:
        raise UnconfirmedOrigin("Не совпадают автор, build или внешний хеш run.json")


def _verify_rows(directory: Path, plan: FeaturePlan, vectors: np.memmap) -> None:
    # Сравнение точных байтов с канонической записью проверяет и экранирование,
    # и все поля, включая индекс и привязку к реальной строке отображения.
    with (directory / plan.csv_name).open("rb") as table:
        header = _csv_header(plan)
        if table.read(len(header)) != header:
            raise CorruptVersion("Неверный заголовок CSV")
        for i in range(len(plan.ids)):
            _check_vector(vectors[i], i, CorruptVersion)
            line = _csv_line(plan, i, vectors[i].tobytes())
            if table.read(len(line)) != line:
                raise CorruptVersion(f"Строка {i}, неверные данные CSV или row_sha256")
        if table.read(1):
            raise CorruptVersion("Лишние байты CSV")


def _verify(directory: Path, plan: FeaturePlan, ref: FeatureRef) -> FeatureView:
    """Общая проверка содержимого. Право внешнего доступа проверяется отдельно."""
    _check_files(directory, {"embeddings.npy", plan.csv_name, "manifest.json", "run.json"})
    path = directory / "embeddings.npy"
    header = _header(len(plan.ids))
    with path.open("rb") as stream:
        if (
            stream.read(len(header)) != header
            or path.stat().st_size != len(header) + len(plan.ids) * ROW_BYTES
        ):
            raise CorruptVersion("Неверный заголовок или размер NPY")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=len(header))
    try:
        _verify_rows(directory, plan, vectors)
        manifest = _manifest(directory, plan)
        raw = canonical(manifest) + b"\n"
        with (directory / "manifest.json").open("rb") as stream:
            if stream.read(len(raw) + 1) != raw:
                raise CorruptVersion("Паспорт не совпадает с планом и хешами файлов")
        if (
            manifest["compatibility_key"],
            manifest["content_fingerprint"],
            manifest["feature_version"],
        ) != (ref.compatibility_key, ref.content_fingerprint, ref.feature_version):
            raise CorruptVersion("Не совпадают закреплённые K, C, V")
        if hashlib.sha256(raw).hexdigest() != ref.manifest_sha256:
            raise UnconfirmedOrigin("Не совпадает внешний хеш manifest.json")
        _check_receipt(directory / "run.json", ref)
        return FeatureView(ref, plan.ids, vectors)
    except BaseException:
        vectors._mmap.close()
        raise


def _directory(root: Path, *parts: str, create: bool = False) -> Path:
    """Проверить компоненты до перехода в них, включая сам корень."""
    path = Path(root.anchor)
    volume = None
    for part in (*root.parts[1:], *parts):
        path = path / part
        if create and not path.exists():
            path.mkdir(exist_ok=True)
        info = path.lstat()
        if path.is_symlink() or path.is_junction() or not stat.S_ISDIR(info.st_mode):
            raise CorruptVersion(f"Недопустимый каталог или ссылка {path}")
        if path == root:
            volume = info.st_dev
        if volume is not None and info.st_dev != volume:
            raise CorruptVersion(f"Переход между томами {path}")
    return path


def _area(scope: str, modality: str, run_id: str, build: int) -> tuple[str, ...]:
    if scope == "pilot":
        return scope, run_id, str(build), modality
    return scope, modality


def _compatible(plan: FeaturePlan, ref: FeatureRef) -> None:
    if not isinstance(ref, FeatureRef) or (ref.scope, ref.modality, ref.compatibility_key) != (
        plan.scope,
        plan.modality,
        plan.compatibility_key,
    ):
        raise IncompatibleVersion("Нужна точная ссылка, совместимая с планом")
    if plan.pinned_version is not None and ref.feature_version != plan.pinned_version:
        raise IncompatibleVersion("В плане закреплена другая V")


def _check_candidate(
    plan: FeaturePlan, ref: FeatureRef, owner: Producer, *, vectors_sha256: str | None = None
) -> None:
    """Без выдачи матрицы и без подтверждения автора. Только для сверки отчёта."""
    _compatible(plan, ref)
    if (owner.run_id, owner.build) != (ref.run_id, ref.build):
        raise UnconfirmedOrigin("Чужой кандидат")
    parts = _area(ref.scope, ref.modality, owner.run_id, owner.build)
    directory = _directory(plan.root, *parts, ref.feature_version)
    with _verify(directory, plan, ref) as view:
        if (
            vectors_sha256 is not None
            and hashlib.sha256(view.vectors).hexdigest() != vectors_sha256
        ):
            raise CorruptVersion("Строки отличаются от результата кодирования")
        raw = canonical(owner.receipt(ref.feature_version)) + b"\n"
        if hashlib.sha256(raw).hexdigest() != ref.run_sha256:
            raise UnconfirmedOrigin("Квитанция не соответствует запуску")


def open_verified(ref: FeatureRef, expected: Expected) -> FeatureView:
    """Открыть только явно закреплённую версию успешного исходного автора."""
    if not isinstance(expected, Expected) or not isinstance(expected.plan, FeaturePlan):
        raise IncompatibleVersion("Нужен независимый план")
    plan, report = expected.plan, expected.report
    _compatible(plan, ref)
    if (
        not isinstance(report, CreatorReport)
        or report.status != "completed"
        or report.role != "created"
        or report.run_id != ref.run_id
    ):
        raise UnconfirmedOrigin("Нет завершённого отчёта первоначального автора")
    if report.ref != ref:
        raise UnconfirmedOrigin("Отчёт не подтверждает закреплённую ссылку")
    try:
        parts = _area(ref.scope, ref.modality, ref.run_id, ref.build)
        directory = _directory(plan.root, *parts, ref.feature_version)
        return _verify(directory, plan, ref)
    except StoreError:
        raise
    except (OSError, ValueError) as exc:
        raise CorruptVersion(f"Ошибка чтения версии {ref.feature_version}: {exc}") from exc


def _rename(source: Path, destination: Path) -> None:
    # На Windows os.rename отказывает и для уже существующего пустого каталога.
    # На POSIX такой каталог мог бы быть замещён.
    if os.name != "nt":
        raise StoreError("Для публикации нужен rename без замещения на Windows")
    os.rename(source, destination)


def _winner(plan: FeaturePlan, producer: Producer, candidate: FeatureRef) -> FeatureRef:
    if plan.scope == "pilot":
        raise IncompatibleVersion("Нельзя повторно использовать построение пилота")
    report = producer.lookup(candidate.feature_version) if producer.lookup else None
    if not isinstance(report, CreatorReport) or not isinstance(report.ref, FeatureRef):
        raise UnconfirmedOrigin("Нет подтверждения победившей версии")
    ref = report.ref
    if ref.run_id == producer.run_id or ref.feature_version != candidate.feature_version:
        raise UnconfirmedOrigin("Нужны исходный автор и точная версия победителя")
    with open_verified(ref, Expected(plan, report)):
        if (
            ref.content_fingerprint != candidate.content_fingerprint
            or ref.manifest_sha256 != candidate.manifest_sha256
        ):
            raise CorruptVersion("Победившая версия отличается от кандидата")
    return ref


@dataclass(slots=True)
class _Publication:
    run_id: str
    build: int
    plan: FeaturePlan
    phase: str = "reserve"
    batch: int | None = None
    staging: Path | None = None
    destination: Path | None = None

    def track(self, batches: Iterable[EmbeddingBatch]) -> Iterable[EmbeddingBatch]:
        iterator = iter(batches)
        self.batch = 1
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                self.batch = None
                return
            yield item
            self.batch += 1


def publish(plan: FeaturePlan, batches: Iterable[EmbeddingBatch], producer: Producer) -> FeatureRef:
    """Создать новую версию. При коллизии науки подтвердить автора через lookup(V)."""
    if not isinstance(plan, FeaturePlan) or not isinstance(producer, Producer):
        raise IncompatibleVersion("Ожидаются FeaturePlan и Producer")
    state = _Publication(producer.run_id, producer.build, plan)
    try:
        area = _area(plan.scope, plan.modality, producer.run_id, producer.build)
        if plan.scope == "pilot":
            parent = _directory(plan.root, *area[:-1], create=True)
            try:
                (parent / plan.modality).mkdir()
            except FileExistsError as exc:
                raise IncompatibleVersion("Для пилота нужно новое построение") from exc
        staging_root = _directory(plan.root, "staging", create=True)
        unique = uuid4().hex
        attempt = staging_root / unique
        attempt.mkdir()
        state.staging = attempt
        pending = attempt / "pending"
        pending.mkdir()
        state.phase = "write"
        candidate = _write_candidate(pending, plan, state.track(batches), producer)
        state.phase = "validate"
        if plan.pinned_version is not None and candidate.feature_version != plan.pinned_version:
            raise IncompatibleVersion("В плане закреплена другая V")
        source = _directory(plan.root, "staging", unique, "pending")
        with _verify(source, plan, candidate):
            pass
        target = _directory(plan.root, *area, create=True)
        state.destination = destination = target / candidate.feature_version
        state.phase = "rename"
        try:
            _rename(source, destination)
        except FileExistsError:
            state.phase = "collision"
            winner = _winner(plan, producer, candidate)
            # Во время lookup состояние staging могло измениться.
            _directory(plan.root, "staging", unique, "pending")
            with _verify(source, plan, candidate):
                pass
            # Удаляем только собственный проверенный дубликат после успешной сверки.
            for name in ("embeddings.npy", plan.csv_name, "manifest.json", "run.json"):
                (source / name).unlink()
            source.rmdir()
            candidate = winner
        state.phase = "cleanup"
        attempt.rmdir()
        return candidate
    except (KeyboardInterrupt, Exception) as exc:
        error = (
            exc
            if isinstance(exc, (KeyboardInterrupt, StoreError))
            else StoreError("Ошибка публикации")
        )
        error.staging = state.staging
        error.destination = state.destination
        error.publication = state
        if error is exc:
            raise
        raise error from exc
