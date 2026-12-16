"""Единая локальная подготовка с публикацией через переименование проверенного каталога."""

import math
import platform
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import PIL

from . import storage
from .base import ID_SCHEMA, DatasetAdapter, DatasetSpec, fingerprint, read_lock, require
from .integrity import diagnostic, file_hash, rgb_hash
from .splits import Partition, PublishedLists, check_partition, published_split, stratified_split


@dataclass(frozen=True)
class _Entry:
    key: tuple[str, int]
    locator: str
    source_split: str
    label: int
    digest: str
    group: str
    offset: int


def _collect(adapter: DatasetAdapter, archive: Path, spool: BinaryIO) -> dict[str, _Entry]:
    spec = adapter.spec
    entries = {}
    for record in adapter.iter_records(archive):
        sid = spec.sample_id(record.key)
        require(sid not in entries and len(entries) < spec.size, f"Повтор или лишняя запись {sid}")
        image = record.image
        require(
            isinstance(image, np.ndarray) and image.shape == spec.shape and image.dtype == np.uint8,
            f"Ожидался RGB uint8 {spec.shape} для {sid}",
        )
        require(
            type(record.class_id) is int and 0 <= record.class_id < len(spec.classes),
            f"Метка {sid}",
        )
        require(
            bool(record.locator) and (record.group_id is None or bool(record.group_id.strip())),
            f"Происхождение или группа {sid}",
        )
        entries[sid] = _Entry(
            record.key,
            record.locator,
            record.source_split or "",
            record.class_id,
            rgb_hash(image),
            record.group_id or "",
            spool.tell(),
        )
        spool.write(image.tobytes(order="C"))
    require(len(entries) == spec.size, "Неполная поставка")
    return entries


def _partition(
    spec: DatasetSpec, entries: dict[str, _Entry], lists: PublishedLists | None, d03: bool
) -> Partition:
    if spec.dataset_id != "eurosat_rgb":
        require(lists is None, "Изменение официальных частей запрещено")
        return Partition(
            {sid: e.source_split for sid, e in entries.items()}, {"method": "official"}
        )
    require(all(not e.source_split for e in entries.values()), "Неожиданная часть EuroSAT")
    if d03:
        return stratified_split({sid: e.label for sid, e in entries.items()})
    require(lists is not None, "Для EuroSAT нужны списки Google Research и TorchGeo")
    return published_split({sid: e.locator for sid, e in entries.items()}, spec.counts, lists)


def _audit(path: Path, entries: dict[str, _Entry], parts: dict[str, str]) -> dict:
    duplicates = defaultdict(list)
    groups = defaultdict(list)
    ids = sorted(entries)
    for sid in ids:
        entry = entries[sid]
        duplicates[entry.digest].append(sid)
        if entry.group:
            groups[entry.group].append(sid)
    storage.write_csv(
        path / "provenance.csv",
        storage.PROVENANCE,
        ((sid, *e.key, e.locator, e.source_split, e.group) for sid, e in sorted(entries.items())),
    )
    duplicate_sets = [items for items in duplicates.values() if len(items) > 1]
    conflicts = 0
    duplicate_rows = []
    for items in duplicate_sets:
        conflict = len({entries[i].label for i in items}) > 1
        conflicts += int(conflict)
        for sid in items:
            duplicate_rows.append(
                (entries[sid].digest, sid, parts[sid], entries[sid].label, int(conflict))
            )
    storage.write_csv(
        path / "duplicates.csv",
        ("content_sha256", "sample_id", "split", "class_id", "conflict"),
        duplicate_rows,
    )
    overlaps = {g for g, items in groups.items() if len({parts[i] for i in items}) > 1}
    storage.write_csv(
        path / "groups.csv",
        ("group_id", "sample_id", "split", "overlap"),
        ((g, i, parts[i], int(g in overlaps)) for g, items in groups.items() for i in items),
    )
    known = sum(map(len, groups.values()))
    status = "verified" if known == len(ids) else "insufficient_metadata"
    if not groups:
        status = "metadata_unavailable"
    if overlaps:
        status = "overlap_detected"
    report = {
        "exact_duplicate_sets": len(duplicate_sets),
        "conflicting_sets": conflicts,
        "group_status": status,
        "group_coverage": known,
        "groups_in_multiple_splits": len(overlaps),
        "review_required": bool(duplicate_sets or overlaps),
        "near_duplicates_checked": False,
        "independence_established": False,
    }
    storage.write_json(path / "validation.json", report)
    require(not conflicts, f"Конфликт меток одинаковых RGB, отчёт в {path}")
    return report


def _write_part(
    path: Path,
    spec: DatasetSpec,
    part: str,
    ids: list[str],
    entries: dict[str, _Entry],
    spool: BinaryIO,
) -> list[int]:
    height, width, _ = spec.shape
    storage.write_csv(
        path / "splits" / f"{part}.csv",
        storage.SAMPLES,
        ((i, sid, part, width, height, entries[sid].digest) for i, sid in enumerate(ids)),
    )
    storage.write_csv(
        path / "references" / f"{part}.csv",
        storage.REFERENCES,
        ((sid, entries[sid].label) for sid in ids),
    )
    # Потоковая запись стандартного NPY без второй полной копии набора в памяти.
    with (path / "images" / f"{part}.npy").open("xb") as stream:
        np.lib.format.write_array_header_1_0(
            stream, {"descr": "|u1", "fortran_order": False, "shape": (len(ids), *spec.shape)}
        )
        size = math.prod(spec.shape)
        for sid in ids:
            spool.seek(entries[sid].offset)
            data = spool.read(size)
            require(len(data) == size, f"Неполная временная запись {sid}")
            stream.write(data)
    counts = Counter(entries[i].label for i in ids)
    return [counts[i] for i in range(len(spec.classes))]


def prepare_dataset(
    adapter: DatasetAdapter,
    archive: Path,
    root: Path,
    *,
    lists: PublishedLists | None = None,
    d03: bool = False,
    code_revision: str | None = None,
) -> Path:
    """Работает только с локальными файлами. Повтор сверяет существующую версию."""
    spec = adapter.spec
    if d03:
        require(spec.dataset_id == "eurosat_rgb" and lists is None, "Недопустимый резерв D03")
        require(
            read_lock().get("approved_eurosat_method") == "D03",
            "Резерв D03 требует отдельного согласования",
        )
    with diagnostic(archive):
        require(file_hash(archive, "md5") == spec.source["md5"], "MD5 поставки не совпадает")
        sha = file_hash(archive)
        staging = root / "staging"
        staging.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix=spec.dataset_id + "-", dir=staging))
        with diagnostic(work):
            return _prepare(adapter, archive, root, work, sha, lists, d03, code_revision)


def _prepare(
    adapter: DatasetAdapter,
    archive: Path,
    root: Path,
    work: Path,
    sha: str,
    lists: PublishedLists | None,
    d03: bool,
    code_revision: str | None,
) -> Path:
    spec = adapter.spec
    path = work / "pending"
    for folder in ("images", "splits", "references", "audit"):
        (path / folder).mkdir(parents=True)
    storage.write_json(
        path / "run.json",
        {
            "created_utc": datetime.now(UTC).isoformat(),
            "code_revision": code_revision,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
    )
    with tempfile.TemporaryFile(dir=work) as spool:
        entries = _collect(adapter, archive, spool)
        require(file_hash(archive) == sha, "Архив изменился во время подготовки")
        partition = _partition(spec, entries, lists, d03)
        counts = check_partition(spec, {i: e.label for i, e in entries.items()}, partition)
        report = _audit(path / "audit", entries, partition.by_id)
        storage.write_csv(
            path / "classes.csv", storage.CLASSES, ((i, *c) for i, c in enumerate(spec.classes))
        )
        frequencies = {}
        for part in counts:
            ids = sorted(i for i, p in partition.by_id.items() if p == part)
            frequencies[part] = _write_part(path, spec, part, ids, entries, spool)
    manifest = {
        "schema_version": storage.SCHEMA,
        "id_schema": ID_SCHEMA,
        "dataset_id": spec.dataset_id,
        "source": spec.source,
        "local_sha256": sha,
        "source_bytes": archive.stat().st_size,
        "shape": spec.shape,
        "dtype": "uint8",
        "layout": "HWC",
        "color": "RGB",
        "num_classes": len(spec.classes),
        "class_counts": frequencies,
        "audit": report,
        "counts": counts,
        "partition": partition.metadata,
        "artifacts": {name: file_hash(path / name) for name in storage.artifact_names(counts)},
    }
    version = fingerprint(manifest)
    storage.write_json(path / "manifest.json", dict(manifest, prepared_version=version))
    candidate = path.rename(work / version)
    storage.validate_dataset(candidate, spec)
    target = root / "prepared" / spec.dataset_id / version
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        storage.validate_dataset(target, spec)
        # Только собственный временный дубль, без удаления произвольного дерева.
        for name in (*manifest["artifacts"], "manifest.json", "run.json"):
            (candidate / name).unlink()
        for folder in ("images", "splits", "references", "audit"):
            (candidate / folder).rmdir()
        candidate.rmdir()
    else:
        candidate.rename(target)
    work.rmdir()
    return target
