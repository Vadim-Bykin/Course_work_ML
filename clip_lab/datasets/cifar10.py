"""Бинарная поставка CIFAR-10. Нумерация записей внутри файла с нуля."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .base import DatasetSpec, SourceRecord, read_lock, require
from .integrity import checked_tar, diagnostic

_NAMES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
_ROOT = "cifar-10-batches-bin/"


class Cifar10Adapter:
    spec = DatasetSpec(
        "cifar10",
        read_lock()["sources"]["cifar10"],
        (32, 32, 3),
        tuple((name, name) for name in _NAMES),
        {"train": 50000, "test": 10000},
    )

    def iter_records(self, archive: Path) -> Iterator[SourceRecord]:
        batches = {f"data_batch_{i}.bin": "train" for i in range(1, 6)}
        batches["test_batch.bin"] = "test"
        meta = _ROOT + "batches.meta.txt"
        expected = {_ROOT + name for name in batches} | {meta}
        with (
            diagnostic(archive),
            checked_tar(archive, max_bytes=190_000_000, max_count=10) as (tar, files),
        ):
            require(
                set(files) - {_ROOT + "readme.html"} == expected, "Неверный состав TAR CIFAR-10"
            )
            require(files[meta].size <= 1024, "Размер словаря CIFAR-10")
            with tar.extractfile(files[meta]) as stream:
                dictionary = stream.read().decode("ascii")
            # В официальном batches.meta.txt за десятым именем следуют два LF.
            if dictionary.endswith("\n\n"):
                dictionary = dictionary[:-1]
            names = dictionary.splitlines()
            require(names == list(_NAMES), "Неверный словарь CIFAR-10")
            count = self.spec.counts["test"]
            for name in batches:
                require(files[_ROOT + name].size == count * 3073, f"Неверная длина {name}")
            for name, part in batches.items():
                with tar.extractfile(files[_ROOT + name]) as stream:
                    for index in range(count):
                        row = stream.read(3073)
                        require(
                            len(row) == 3073 and row[0] < len(names),
                            f"Запись или метка {name} #{index}",
                        )
                        pixels = np.frombuffer(row, dtype=np.uint8, offset=1)
                        image = pixels.reshape(3, 32, 32).transpose(1, 2, 0).copy()
                        yield SourceRecord((name, index), name, image, row[0], part)
