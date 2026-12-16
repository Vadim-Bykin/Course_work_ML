"""Контракт между поставщиками данных и общей подготовкой."""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

LOCK_PATH = Path(__file__).resolve().parents[2] / "configs" / "datasets.lock.json"
PARTS = ("train", "val", "test")
ID_SCHEMA = "clip-lab-sample-v1"
RGB = NDArray[np.uint8]


class DatasetError(ValueError):
    """Нарушена целостность входа или сохранённой версии."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetError(message)


def canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_lock(path: Path = LOCK_PATH) -> dict:
    lock = json.loads(path.read_text(encoding="utf-8"))
    require(
        isinstance(lock, dict)
        and lock.get("schema_version") == 1
        and isinstance(lock.get("prepared"), dict)
        and isinstance(lock.get("sources"), dict),
        f"Несовместимый формат lock-файла {path}",
    )
    return lock


@dataclass(frozen=True)
class DatasetSpec:
    dataset_id: str
    source: dict[str, str]
    shape: tuple[int, int, int]
    classes: tuple[tuple[str, str], ...]
    counts: dict[str, int]

    def __post_init__(self) -> None:
        require(bool(re.fullmatch("[a-z][a-z0-9_]*", self.dataset_id)), "Недопустимый dataset_id")
        require(
            len(self.shape) == 3
            and self.shape[2] == 3
            and all(type(n) is int and n > 0 for n in self.shape),
            "Неверная форма RGB",
        )
        require(
            bool(self.counts)
            and set(self.counts) <= set(PARTS)
            and all(type(n) is int and n > 0 for n in self.counts.values()),
            "Неверные части или размеры",
        )
        require(
            bool(self.classes)
            and all(len(pair) == 2 and all(s.strip() for s in pair) for pair in self.classes)
            and all(
                len(set(column)) == len(self.classes) for column in zip(*self.classes, strict=True)
            ),
            "Неверный словарь классов",
        )
        require(
            bool(self.source.get("version"))
            and bool(re.fullmatch("[0-9a-f]{32}", self.source.get("md5", ""))),
            "Не указана версия или MD5 источника",
        )

    @property
    def size(self) -> int:
        return sum(self.counts.values())

    def sample_id(self, key: tuple[str, int]) -> str:
        name, index = key
        require(bool(name) and type(index) is int and index >= 0, "Некорректный ключ записи")
        return fingerprint([ID_SCHEMA, self.dataset_id, self.source["version"], name, index])


@dataclass(frozen=True)
class SourceRecord:
    """Только для подготовки. key — исходная сущность и номер записи с нуля."""

    key: tuple[str, int]
    locator: str
    image: RGB
    class_id: int
    source_split: str | None = None
    group_id: str | None = None


class DatasetAdapter(Protocol):
    spec: DatasetSpec

    def iter_records(self, archive: Path) -> Iterator[SourceRecord]: ...


@dataclass(frozen=True, slots=True)
class ImageSample:
    sample_id: str
    image: RGB
