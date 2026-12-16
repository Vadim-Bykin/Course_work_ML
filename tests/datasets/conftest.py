"""Миниатюрные поставки. Меняем только размеры частей и контрольные суммы фикстур."""

import hashlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clip_lab.datasets import DatasetAdapter, DatasetSpec, SourceRecord


def miniature(adapter: DatasetAdapter, path: Path, counts: dict[str, int]) -> None:
    adapter.spec = replace(
        adapter.spec,
        counts=counts,
        source={
            "version": "fixture-v1",
            "md5": hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            "md5_source": "synthetic",
        },
    )


class SyntheticDatasetAdapter:
    """Только для проверки расширяемости."""

    def __init__(self, path: Path) -> None:
        self.spec = DatasetSpec(
            "synthetic",
            {
                "version": "v1",
                "md5": hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest(),
            },
            (4, 7, 3),
            (("a", "A"), ("b", "B"), ("c", "C")),
            {"train": 6, "val": 3, "test": 3},
        )
        self.reverse = False
        self.mode = "regular"

    def iter_records(self, archive: Path) -> Iterator[SourceRecord]:
        indices = list(range(self.spec.size))
        if self.reverse:
            indices.reverse()
        for i in indices:
            part = "train" if i < 6 else "val" if i < 9 else "test"
            image = np.full(self.spec.shape, i, dtype=np.uint8)
            key = ("source", i)
            group = f"g{i}"
            if i == 9:
                if self.mode in ("duplicate", "conflict"):
                    image[:] = int(self.mode == "conflict")
                if self.mode == "overlap":
                    group = "g0"
                if self.mode == "missing":
                    continue
                if self.mode == "repeat":
                    key = ("source", 0)
                if self.mode == "float":
                    image = image.astype(float)
                if self.mode == "bad_split":
                    part = "val"
            yield SourceRecord(key, f"class_{i % 3}/hidden_{i}", image, i % 3, part, group)


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[SyntheticDatasetAdapter, Path]:
    path = tmp_path / "fixture"
    path.write_bytes(b"synthetic-input")
    return SyntheticDatasetAdapter(path), path
