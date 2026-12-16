"""Проверка всех заголовков NPZ до потокового чтения пикселей."""

import io
import math
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.lib import format as npy

from .base import DatasetSpec, SourceRecord, read_lock, require
from .integrity import diagnostic, zip_members

_NAMES = (
    "basophil",
    "eosinophil",
    "erythroblast",
    "immature granulocytes(myelocytes, metamyelocytes and promyelocytes)",
    "lymphocyte",
    "monocyte",
    "neutrophil",
    "platelet",
)


def _header(stream: BinaryIO, item: zipfile.ZipInfo, expected: tuple[int, ...]) -> None:
    version = npy.read_magic(stream)
    readers = {(1, 0): npy.read_array_header_1_0, (2, 0): npy.read_array_header_2_0}
    require(version in readers, f"Версия NPY {version}")
    # NumPy проверяет max_header_size уже после чтения объявленного объёма.
    width = 2 if version == (1, 0) else 4
    prefix = stream.read(width)
    length = int.from_bytes(prefix, "little")
    require(len(prefix) == width and 0 < length <= 10_000, f"Размер заголовка {item.filename}")
    header = io.BytesIO(prefix + stream.read(length))
    shape, fortran, dtype = readers[version](header)
    require(shape == expected and not fortran, f"Неверная форма или порядок {item.filename}")
    valid_type = dtype == np.uint8 if len(shape) == 4 else dtype.kind in "iu"
    require(valid_type and not dtype.hasobject, f"Недопустимый тип {item.filename}")
    require(
        stream.tell() + math.prod(expected) * dtype.itemsize == item.file_size,
        f"Неверная длина {item.filename}",
    )


class BloodMnistAdapter:
    spec = DatasetSpec(
        "bloodmnist_224",
        read_lock()["sources"]["bloodmnist_224"],
        (224, 224, 3),
        tuple((name, name) for name in _NAMES),
        {"train": 11959, "val": 1712, "test": 3421},
    )

    def iter_records(self, archive: Path) -> Iterator[SourceRecord]:
        row_bytes = math.prod(self.spec.shape)
        shapes = {}
        for part, count in self.spec.counts.items():
            shapes[f"{part}_images.npy"] = (count, *self.spec.shape)
            shapes[f"{part}_labels.npy"] = (count, 1)
        with diagnostic(archive), zipfile.ZipFile(archive) as source:
            files = zip_members(
                source,
                max_count=6,
                max_bytes=self.spec.size * (row_bytes + 8) + 60000,
                max_item=max(self.spec.counts.values()) * row_bytes + 10000,
            )
            require({item.filename for item in files} == set(shapes), "Неверные ключи NPZ")
            for item in files:
                with source.open(item) as stream:
                    _header(stream, item, shapes[item.filename])
            for part, count in self.spec.counts.items():
                with source.open(f"{part}_labels.npy") as stream:
                    labels = np.load(stream, allow_pickle=False)
                require(
                    bool(np.all((labels >= 0) & (labels < len(self.spec.classes)))),
                    f"Метки {part} вне словаря",
                )
                name = f"{part}_images"
                item = source.getinfo(name + ".npy")
                with source.open(item) as stream:
                    _header(stream, item, shapes[item.filename])
                    for index in range(count):
                        data = stream.read(row_bytes)
                        require(len(data) == row_bytes, f"Обрезан массив {name} #{index}")
                        pixels = np.frombuffer(data, dtype=np.uint8).reshape(self.spec.shape)
                        yield SourceRecord((name, index), name, pixels, int(labels[index, 0]), part)
