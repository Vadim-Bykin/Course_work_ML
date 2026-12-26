"""Детерминированное хранение и отдельные операции чтения изображений и эталонов."""

import csv
import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from weakref import WeakKeyDictionary

import numpy as np

from . import audit, splits
from .base import ID_SCHEMA, PARTS, DatasetSpec, ImageSample, canonical, fingerprint, require
from .integrity import diagnostic, file_hash, rgb_hash
from .pilot_input import _CSV, _NPY, PilotMetadata, _check_context

SCHEMA = 1
CLASSES = ("class_id", "source_name", "display_name")
SAMPLES = ("row_index", "sample_id", "split", "width", "height", "content_sha256")
REFERENCES = ("sample_id", "class_id")
PROVENANCE = (
    "sample_id",
    "source_key",
    "source_index",
    "source_locator",
    "source_split",
    "group_id",
)
AUDIT_FILES = (
    "audit/provenance.csv",
    "audit/groups.csv",
    "audit/duplicates.csv",
    "audit/validation.json",
)


def write_json(path: Path, value: object) -> None:
    path.write_bytes(canonical(value) + b"\n")


def write_csv(path: Path, columns: tuple[str, ...], rows: Iterable[tuple]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _plain_lines(lines: Iterable[str]) -> Iterator[str]:
    # Все шесть полей train записаны без кавычек, конец каждой строки — LF.
    for i, line in enumerate(lines):
        require(
            line.endswith("\n") and "\r" not in line and '"' not in line, f"Формат CSV train #{i}"
        )
        yield line


def _rows(path: Path, columns: tuple[str, ...], *, plain: bool = False) -> Iterator[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(_plain_lines(stream) if plain else stream, strict=True)
        require(next(reader, None) == list(columns), f"Неверные столбцы {path.name}")
        for row in reader:
            require(len(row) == len(columns), f"Строка {reader.line_num} в {path.name}")
            yield row


def artifact_names(parts: Iterable[str]) -> set[str]:
    names = {"classes.csv", *AUDIT_FILES}
    for part in parts:
        names.update((f"images/{part}.npy", f"splits/{part}.csv", f"references/{part}.csv"))
    return names


def _manifest(path: Path) -> dict:
    value = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    require(
        isinstance(value, dict)
        and value.get("schema_version") == SCHEMA
        and value.get("id_schema") == ID_SCHEMA,
        "Несовместимая версия формата",
    )
    version = value.pop("prepared_version")
    require(
        version == fingerprint(value) and version == path.name, "Несовместимый prepared_version"
    )
    require(
        (value["dtype"], value["layout"], value["color"]) == ("uint8", "HWC", "RGB"),
        "Несовместимый формат изображения",
    )
    require(
        set(value["counts"]) <= set(PARTS)
        and set(value["artifacts"]) == artifact_names(value["counts"]),
        "Неверный перечень файлов",
    )
    return dict(value, prepared_version=version)


def _checked(path: Path, manifest: dict, name: str) -> Path:
    file = path / name
    require(
        not file.is_symlink() and file_hash(file) == manifest["artifacts"][name],
        f"SHA-256 файла {name}",
    )
    return file


def _array(
    file: Path, count: int, shape: tuple[int, int, int], *, pilot: bool = False
) -> np.memmap:
    if pilot:
        with file.open("rb") as stream:
            require(np.lib.format.read_magic(stream) == (1, 0), "Версия NPY train")
    array = np.load(file, mmap_mode="r", allow_pickle=False)
    require(
        isinstance(array, np.memmap)
        and array.dtype == np.uint8
        and shape[2] == 3
        and array.shape == (count, *shape)
        and array.flags.c_contiguous,
        f"Тип или форма {file.name}",
    )
    if pilot:
        require(file.stat().st_size == array.offset + array.nbytes, "Размер NPY train")
    return array


def _sample_rows(
    listing: Path, part: str, count: int, shape: tuple[int, int, int], *, pilot: bool = False
) -> Iterator[tuple[str, str]]:
    height, width, _ = shape
    previous = ""
    rows = 0
    for i, (index, sid, split, w, h, digest) in enumerate(_rows(listing, SAMPLES, plain=pilot)):
        require(
            i < count
            and (index, split, w, h) == (str(i), part, str(width), str(height))
            and sid > previous,
            f"Неверный порядок строк {part} #{i}",
        )
        if pilot:
            require(
                all(re.fullmatch("[0-9a-f]{64}", v) for v in (sid, digest)),
                f"Формат хешей train #{i}",
            )
        previous = sid
        rows += 1
        yield sid, digest
    require(rows == count, f"Неверное количество строк {part}")


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class VerifiedPart:
    """Проверены файлы и оба префикса. RGB проверяется при выдаче каждой строки."""

    metadata: PilotMetadata
    ids: tuple[str, ...]
    tail_ids: tuple[str, ...]


# Привязка по идентичности. Массив только для чтения живёт вместе с допуском.
_verified: WeakKeyDictionary[VerifiedPart, tuple[np.memmap, tuple[tuple[str, str], ...]]] = (
    WeakKeyDictionary()
)


def verify_train(metadata: PilotMetadata) -> VerifiedPart:
    """Проверить оба файла целиком до первого чтения RGB, сохранить только префикс CSV."""
    with diagnostic("Допуск train"):
        _check_context(metadata)
        directory = metadata.directory
        evidence = {"artifacts": {_CSV: metadata.split_sha256, _NPY: metadata.images_sha256}}
        listing = _checked(directory, evidence, _CSV)
        records = []
        for row in _sample_rows(
            listing, metadata.split, metadata.count, metadata.shape, pilot=True
        ):
            if len(records) < metadata.size:
                records.append(row)
        ids = tuple(sid for sid, _ in records)
        tail = ids[: metadata.tail_size]
        require(
            len(ids) == metadata.size and fingerprint(ids) == metadata.ids_sha256, "H первых 128 ID"
        )
        require(fingerprint(tail) == metadata.tail_ids_sha256, "H первых 127 ID")
        file = _checked(directory, evidence, _NPY)
        with diagnostic(file):
            array = _array(file, metadata.count, metadata.shape, pilot=True)
        part = VerifiedPart(metadata, ids, tail)
        _verified[part] = (array, tuple(records))
        return part


def _images(
    path: Path,
    manifest: dict,
    part: str,
    *,
    digests: dict[str, str] | None = None,
    verified: VerifiedPart | None = None,
) -> Iterator[ImageSample]:
    name = f"images/{part}.npy"
    if verified is None:
        require(part in manifest["counts"], f"Неизвестная часть {part}")
        listing = _checked(path, manifest, f"splits/{part}.csv")
        if digests is None:
            _checked(path, manifest, name)
        count = manifest["counts"][part]
        shape = tuple(manifest["shape"])
        array = _array(path / name, count, shape)
        rows = _sample_rows(listing, part, count, shape)
    else:
        array, records = _verified[verified]
        rows = iter(records)
    for i, (sid, digest) in enumerate(rows):
        if verified is not None:
            require(sid == verified.ids[i], f"Порядок ID train #{i}")
        if digests is not None or verified is not None:
            where = f"{part} #{i}" if verified is not None else f"{part} #{i} {sid}"
            require(rgb_hash(array[i]) == digest, f"Несовпадение RGB {where}")
        if digests is not None:
            digests[sid] = digest
        yield ImageSample(sid, array[i])
    if digests is not None:
        _checked(path, manifest, name)


class _Default(Enum):
    ORDINARY = 0


def iter_images(
    path: Path, part: str, *, verified_part: VerifiedPart | _Default = _Default.ORDINARY
) -> Iterator[ImageSample]:
    """Без аргумента — обычный Э2. При явном допуске — только проверенный префикс."""
    with diagnostic(path):
        if verified_part is not _Default.ORDINARY:
            require(
                type(verified_part) is VerifiedPart and verified_part in _verified,
                "Недействительный допуск train",
            )
            metadata = verified_part.metadata
            require(path == metadata.directory and part == metadata.split, "Путь или часть train")
            _check_context(metadata)
            yield from _images(path, {}, part, verified=verified_part)
            return
        manifest = _manifest(path)
        require(path.parent.name == manifest["dataset_id"], "Версия не опубликована")
        yield from _images(path, manifest, part)


def load_classes(path: Path) -> tuple[tuple[str, str], ...]:
    with diagnostic(path):
        file = _checked(path, _manifest(path), "classes.csv")
        classes = []
        for i, (index, source, display) in enumerate(_rows(file, CLASSES)):
            require(index == str(i), "Нарушен порядок словаря")
            classes.append((source, display))
        return tuple(classes)


def load_references(path: Path, part: str) -> dict[str, int]:
    """Тестовые эталоны после подготовки предназначены только для оценки готовых ответов."""
    with diagnostic(path):
        manifest = _manifest(path)
        require(part in manifest["counts"], f"Неизвестная часть {part}")
        file = _checked(path, manifest, f"references/{part}.csv")
        result = {}
        for sid, label in _rows(file, REFERENCES):
            require(
                sid not in result and 0 <= int(label) < manifest["num_classes"],
                f"Ошибка эталона {sid}",
            )
            result[sid] = int(label)
        require(len(result) == manifest["counts"][part], f"Число эталонов {part}")
        return result


def load_provenance(path: Path) -> Iterator[dict[str, str]]:
    with diagnostic(path):
        file = _checked(path, _manifest(path), "audit/provenance.csv")
        for row in _rows(file, PROVENANCE):
            yield dict(zip(PROVENANCE, row, strict=True))


def _check_details(path: Path, columns: tuple[str, ...], expected: list[tuple]) -> None:
    require(
        list(_rows(path, columns)) == [list(map(str, row)) for row in expected],
        f"Строки {path.name} расходятся с данными",
    )


def _check_provenance(
    path: Path, spec: DatasetSpec, partition: dict, membership: dict[str, str]
) -> dict[str, str]:
    """Сверяет исходные записи с частями и возвращает известные группы объектов."""
    method = partition["method"]
    groups = {}
    names = {part: [] for part in spec.counts}
    for row in load_provenance(path):
        sid = row["sample_id"]
        require(
            sid == spec.sample_id((row["source_key"], int(row["source_index"])))
            and sid in membership,
            f"Происхождение {sid}",
        )
        part = membership.pop(sid)
        original = part if method == "official" else ""
        require(row["source_split"] == original, f"Изменена официальная часть {sid}")
        group = row["group_id"]
        if group:
            groups[sid] = group
        if method in ("google-research", "torchgeo-published"):
            names[part].append(PurePosixPath(row["source_locator"]).name)
    require(not membership, "Нет сведений о происхождении")
    if method == "torchgeo-published":
        require(
            partition == splits.torchgeo_metadata(splits.read_lock()),
            "Несовместимый паспорт TorchGeo",
        )
    if method in ("google-research", "torchgeo-published"):
        require(
            len({n.casefold() for part in names.values() for n in part}) == spec.size,
            "Неоднозначные имена EuroSAT",
        )
        for part in PARTS:
            source = partition["files"][part]
            if method == "google-research":
                require(
                    source.get("google_url") == partition["pins"]["primary"] + f"eurosat-{part}.txt"
                    and len(source.get("google_local_sha256", "")) == 64,
                    f"Отсутствуют сведения о первичном списке Google Research {part}",
                )
            require(
                source["normalized_local_sha256"] == fingerprint(sorted(names[part]))
                and source["torchgeo_local_sha256"] == partition["pins"]["mirror_sha256"][part],
                f"Несовместимый список Google Research или TorchGeo {part}",
            )
    return groups


def validate_dataset(path: Path, expected: DatasetSpec | None = None) -> dict:
    """Полная проверка в контуре подготовки, включая каждую строку изображения."""
    with diagnostic(path):
        manifest = _manifest(path)
        classes = load_classes(path)
        spec = DatasetSpec(
            manifest["dataset_id"],
            manifest["source"],
            tuple(manifest["shape"]),
            classes,
            manifest["counts"],
        )
        require(len(classes) == manifest["num_classes"], "Число классов")
        method = manifest["partition"]["method"]
        if expected is not None:
            require(spec.dataset_id == expected.dataset_id, "Неверный dataset_id")
            require(spec.source == expected.source, "Несовместимая поставка — источник")
            require(spec.shape == expected.shape, "Несовместимое разрешение RGB")
            require(spec.classes == expected.classes, "Несовместимая поставка — словарь классов")
            require(spec.size == expected.size, "Неверное количество объектов")
        require(
            spec.counts == splits.split_counts(expected or spec, method),
            "Размеры частей не совпадают",
        )
        membership = {}
        labels = {}
        digests = {}
        for part in spec.counts:
            ids = [sample.sample_id for sample in _images(path, manifest, part, digests=digests)]
            refs = load_references(path, part)
            require(ids == list(refs), f"Идентификаторы эталонов {part}")
            require(membership.keys().isdisjoint(ids), f"Пересечение частей {part}")
            membership.update(dict.fromkeys(ids, part))
            labels.update(refs)
            counts = Counter(refs.values())
            require(
                [counts[i] for i in range(len(classes))] == manifest["class_counts"][part]
                and len(counts) == len(classes),
                f"Распределение классов {part}",
            )
        if method == "D03":
            replay = splits.stratified_split(labels)
            require(
                replay.metadata == manifest["partition"] and replay.by_id == membership,
                "Параметры или состав разбиения D03 не совпадают",
            )
        groups = _check_provenance(path, spec, manifest["partition"], membership.copy())
        for name in AUDIT_FILES:
            if name != "audit/provenance.csv":
                _checked(path, manifest, name)
        require(
            json.loads((path / "audit/validation.json").read_bytes()) == manifest["audit"],
            "Неверный результат аудита",
        )
        result = audit.inspect_records(digests, labels, membership, groups)
        report = audit.checked_report(
            spec, manifest["local_sha256"], result, manifest["artifacts"]["audit/duplicates.csv"]
        )
        require(
            canonical(report) == canonical(manifest["audit"]),
            "Результат аудита расходится с данными",
        )
        _check_details(path / "audit/duplicates.csv", audit.DUPLICATES, result.duplicates)
        _check_details(path / "audit/groups.csv", audit.GROUPS, result.groups)
        return manifest


def _check_review(manifest: dict, reviews: dict) -> None:
    key = manifest["dataset_id"]
    if not manifest["audit"]["review_required"]:
        require(key not in reviews, f"Лишнее решение по аудиту {key}")
        return
    review = reviews.get(key)
    require(isinstance(review, dict), f"Требуется решение по аудиту {key}")
    require(
        review.get("prepared_version") == manifest["prepared_version"]
        and review.get("audit_sha256") == manifest["artifacts"]["audit/validation.json"],
        f"Решение по аудиту {key} относится к другой версии или отчёту",
    )
    reason = review.get("reason")
    require(
        review.get("decision") == "retain" and isinstance(reason, str) and bool(reason.strip()),
        f"Нет решения сохранить состав и обоснования по аудиту {key}",
    )


def build_lock(
    pins: dict, paths: Iterable[Path], *, expected: Mapping[str, DatasetSpec] | None = None
) -> dict:
    """Создаёт кандидата для ревью в памяти. Запись в Git не выполняется."""
    if expected is None:
        from .bloodmnist import BloodMnistAdapter
        from .cifar10 import Cifar10Adapter
        from .eurosat import EuroSatAdapter

        expected = {
            cls.spec.dataset_id: cls.spec
            for cls in (Cifar10Adapter, EuroSatAdapter, BloodMnistAdapter)
        }
    require(
        pins.get("schema_version") == 1
        and bool(expected)
        and isinstance(pins.get("sources"), dict)
        and expected.keys() == pins["sources"].keys(),
        "Неверный комплект ожидаемых спецификаций",
    )
    reviews = pins.get("audit_reviews", {})
    require(
        isinstance(reviews, dict) and reviews.keys() <= expected.keys(),
        "Неверный набор решений по аудиту",
    )
    prepared = {}
    for path in paths:
        key = path.parent.name
        require(key in expected and key not in prepared, f"Неожиданный или повторный набор {key}")
        spec = expected[key]
        require(
            isinstance(spec, DatasetSpec) and spec.dataset_id == key, f"Неверный dataset_id {key}"
        )
        manifest = validate_dataset(path, spec)
        require(
            pins["sources"][key] == spec.source,
            f"Неверный источник {key}",
        )
        if key == "bloodmnist_224":
            report = manifest["audit"]
            require(
                canonical(pins.get("bloodmnist_exception"))
                == canonical(report.get("conflict_exception")),
                "Несовместимое исключение BloodMNIST",
            )
            if "sensitivity" in report:
                plan = report["sensitivity"]
                require(
                    pins.get("bloodmnist_sensitivity")
                    == {k: plan[k] for k in ("test_indices", "sample_ids_sha256")},
                    "Несовместимый список исключений BloodMNIST",
                )
        _check_review(manifest, reviews)
        method = manifest["partition"]["method"]
        if key == "eurosat_rgb":
            require(
                method == pins.get("approved_eurosat_method"),
                "Метод разбиения EuroSAT не согласован или не совпадает с выбранным",
            )
        if method in ("google-research", "torchgeo-published"):
            require(
                pins.get("eurosat_candidate") == manifest["partition"]["pins"],
                "Несовместимые списки",
            )
        if method == "torchgeo-published":
            files = manifest["partition"]["files"]
            require(
                pins.get("torchgeo_normalized_sha256")
                == {part: files[part]["normalized_local_sha256"] for part in PARTS},
                "Несовместимый состав списков TorchGeo",
            )
        prepared[key] = {
            field: manifest[field]
            for field in ("prepared_version", "local_sha256", "partition", "artifacts")
        }
    require(prepared.keys() == pins["sources"].keys(), "Неполный комплект lock-файла")
    return dict(pins, prepared=prepared)


def verify_lock(
    lock: dict, paths: Iterable[Path], *, expected: Mapping[str, DatasetSpec] | None = None
) -> None:
    require(
        lock.get("schema_version") == 1 and bool(lock.get("prepared")),
        "Пустой или несовместимый lock-файл",
    )
    require(build_lock(lock, paths, expected=expected) == lock, "Несовпадение с datasets.lock.json")
