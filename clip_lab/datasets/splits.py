"""Закреплённые списки TorchGeo, сверка двух источников и явный резерв D03."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .base import PARTS, DatasetSpec, fingerprint, read_lock, require


@dataclass(frozen=True)
class PublishedLists:
    google: Path | None
    torchgeo: Path


@dataclass(frozen=True)
class Partition:
    by_id: dict[str, str]
    metadata: dict


def _names(data: bytes, source: Path) -> set[str]:
    lines = data.decode("utf-8-sig").replace("\r\n", "\n").split("\n")
    names = [line.strip(" \t") for line in lines if line.strip(" \t")]
    require(
        all(re.fullmatch(r"[A-Za-z]+_[0-9]+\.jpg", n) for n in names), f"Неверное имя в {source}"
    )
    require(len(names) == len(set(names)), f"Повтор имени в {source}")
    return set(names)


def torchgeo_metadata(lock: dict) -> dict:
    """Независимый эталон для сверки паспорта без доступа к исходным файлам."""
    require(
        lock.get("approved_eurosat_method") == "torchgeo-published",
        "Метод разбиения TorchGeo не согласован",
    )
    pins = lock["eurosat_candidate"]
    return {
        "method": "torchgeo-published",
        "source": "TorchGeo",
        "google_verification": {"performed": False, "reason": "HTTP 403"},
        "pins": pins,
        "files": {
            part: {
                "torchgeo_url": pins["mirror"] + pins["revision"] + f"/eurosat-{part}.txt",
                "torchgeo_local_sha256": pins["mirror_sha256"][part],
                "normalized_local_sha256": lock["torchgeo_normalized_sha256"][part],
            }
            for part in PARTS
        },
    }


def published_split(
    locators: dict[str, str], counts: dict[str, int], lists: PublishedLists
) -> Partition:
    lock = read_lock()
    pins = lock["eurosat_candidate"]
    expected = torchgeo_metadata(lock) if lists.google is None else None
    index = {PurePosixPath(path).name: sid for sid, path in locators.items()}
    require(len(index) == len(locators), "Неоднозначные имена EuroSAT")
    by_id = {}
    sources = {}
    for part in PARTS:
        name = f"eurosat-{part}.txt"
        mirror = lists.torchgeo / name
        require(mirror.stat().st_size <= 2_000_000, f"Размер списка {name}")
        copy = mirror.read_bytes()
        digest = hashlib.sha256(copy).hexdigest()
        require(digest == pins["mirror_sha256"][part], f"SHA-256 копии TorchGeo {name}")
        names = _names(copy, mirror)
        if lists.google is not None:
            primary = lists.google / name
            require(not primary.samefile(mirror), f"Нужны два отдельных источника {name}")
            require(primary.stat().st_size <= 2_000_000, f"Размер списка {name}")
            raw = primary.read_bytes()
            require(names == _names(raw, primary), f"Расхождение Google и TorchGeo {name}")
        require(len(names) == counts[part], f"Размер части {part}")
        for filename in sorted(names):
            require(filename in index, f"Отсутствует {filename}")
            sid = index[filename]
            require(sid not in by_id, f"Пересечение частей {filename}")
            by_id[sid] = part
        sources[part] = {
            "torchgeo_url": pins["mirror"] + pins["revision"] + "/" + name,
            "torchgeo_local_sha256": digest,
            "normalized_local_sha256": fingerprint(sorted(names)),
        }
        if lists.google is not None:
            sources[part].update(
                google_url=pins["primary"] + name,
                google_local_sha256=hashlib.sha256(raw).hexdigest(),
            )
    require(by_id.keys() == locators.keys(), "Неполное покрытие EuroSAT")
    if expected is not None:
        require(sources == expected["files"], "Несовместимый состав списков TorchGeo")
        return Partition(by_id, expected)
    return Partition(by_id, {"method": "google-research", "pins": pins, "files": sources})


def stratified_split(labels: dict[str, int]) -> Partition:
    import sklearn
    from sklearn.model_selection import train_test_split

    ids = sorted(labels)
    train, rest = train_test_split(
        ids, test_size=0.30, random_state=42, stratify=[labels[i] for i in ids]
    )
    val, test = train_test_split(
        rest, test_size=0.5, random_state=42, stratify=[labels[i] for i in rest]
    )
    assignments = {
        i: part for part, items in zip(PARTS, (train, val, test), strict=True) for i in items
    }
    return Partition(
        dict(sorted(assignments.items())),
        {
            "method": "D03",
            "random_state": [42, 42],
            "test_size": [0.30, 0.5],
            "sklearn": sklearn.__version__,
            "input_order_sha256": fingerprint(ids),
        },
    )


def split_counts(spec: DatasetSpec, method: str) -> dict[str, int]:
    """Допустимые размеры для подготовки и независимой проверки одной и той же схемы."""
    if spec.dataset_id != "eurosat_rgb":
        require(method == "official", f"Недопустимый метод разбиения {spec.dataset_id}")
        return spec.counts
    require(
        method in ("google-research", "torchgeo-published", "D03"),
        "Неизвестный метод разбиения EuroSAT",
    )
    if method == "D03":
        require(spec.size % 20 == 0, "Размер EuroSAT для D03")
        return {
            "train": spec.size * 14 // 20,
            "val": spec.size * 3 // 20,
            "test": spec.size * 3 // 20,
        }
    return spec.counts


def check_partition(
    spec: DatasetSpec, labels: dict[str, int], partition: Partition
) -> dict[str, int]:
    require(
        labels.keys() == partition.by_id.keys() and len(labels) == spec.size,
        "Неполное покрытие выборок",
    )
    counts = split_counts(spec, partition.metadata["method"])
    require(Counter(partition.by_id.values()) == counts, "Неверная численность частей")
    for part in counts:
        frequencies = Counter(labels[i] for i, p in partition.by_id.items() if p == part)
        require(set(frequencies) == set(range(len(spec.classes))), f"Неполный словарь в {part}")
        if spec.dataset_id == "cifar10":
            require(len(set(frequencies.values())) == 1, f"Дисбаланс CIFAR-10 в {part}")
    return counts
