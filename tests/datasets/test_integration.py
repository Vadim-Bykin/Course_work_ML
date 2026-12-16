"""Только после получения поставок и заполнения фактического lock-файла."""

from pathlib import Path

import pytest

from clip_lab.datasets import read_lock, verify_lock
from clip_lab.datasets.integrity import file_hash


@pytest.mark.dataset_integration
def test_local_deliveries() -> None:
    lock = read_lock()
    assert lock["prepared"].keys() == lock["sources"].keys(), "Нет принятого комплекта данных"
    root = Path(__file__).resolve().parents[2] / "data"
    paths = []
    for name, pins in lock["sources"].items():
        archive = root / "raw" / name / pins["filename"]
        entry = lock["prepared"][name]
        assert file_hash(archive, "md5") == pins["md5"]
        assert file_hash(archive) == entry["local_sha256"]
        paths.append(root / "prepared" / name / entry["prepared_version"])
    verify_lock(lock, paths)
