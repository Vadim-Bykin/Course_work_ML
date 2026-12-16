import io
import stat
import tarfile
import zipfile
from pathlib import Path

import pytest

from clip_lab.datasets import DatasetError, DatasetSpec, read_lock
from clip_lab.datasets.integrity import checked_tar, zip_members


@pytest.mark.parametrize(
    "filename",
    [
        "/bad",
        "../bad",
        "root/../bad",
        "C:/bad",
        r"root\bad",
        "CON.txt",
        "bad:stream",
        "./bad",
        "dir//bad",
        "bad.",
    ],
)
def test_zip_paths(filename: str) -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(filename, b"file")
    # При записи на Windows zipfile сам заменяет обратную косую черту.
    if "\\" in filename:
        data = io.BytesIO(data.getvalue().replace(b"root/bad", rb"root\bad"))
    with zipfile.ZipFile(data) as archive, pytest.raises(DatasetError, match="путь"):
        zip_members(archive, max_count=1, max_bytes=4, max_item=4)


@pytest.mark.parametrize("issue", ["case", "link", "fifo", "count", "total", "item"])
def test_zip_limits(issue: str) -> None:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("a", b"1234")
        entry = zipfile.ZipInfo("A" if issue == "case" else "b")
        if issue in {"link", "fifo"}:
            entry.external_attr = (stat.S_IFLNK if issue == "link" else stat.S_IFIFO) << 16
        archive.writestr(entry, b"1234")
    with zipfile.ZipFile(data) as archive, pytest.raises(DatasetError):
        zip_members(
            archive,
            max_count=1 if issue == "count" else 2,
            max_bytes=7 if issue == "total" else 8,
            max_item=3 if issue == "item" else 4,
        )


@pytest.mark.parametrize("size,count", [(100, 10), (10240, 1)])
def test_tar_limits(tmp_path: Path, size: int, count: int) -> None:
    file = tmp_path / "test.tar.gz"
    with tarfile.open(file, "w:gz") as archive:
        for name in ("a", "b"):
            archive.addfile(tarfile.TarInfo(name))
    with pytest.raises(DatasetError), checked_tar(file, max_count=count, max_bytes=size):
        pytest.fail("Недопустимый архив принят")


def test_published_pins() -> None:
    lock = read_lock()
    assert {k: v["md5"] for k, v in lock["sources"].items()} == {
        "cifar10": "c32a1d4ab5d03f1284b67883e8d87530",
        "eurosat_rgb": "f46e308c4d50d4bf32fedad2d3d62f3b",
        "bloodmnist_224": "b718ff6835fcbdb22ba9eacccd7b2601",
    }
    assert all(v["md5_source"].startswith("https://") for v in lock["sources"].values())
    assert len(lock["eurosat_candidate"]["revision"]) == 40
    assert all(len(s) == 64 for s in lock["eurosat_candidate"]["mirror_sha256"].values())


@pytest.mark.parametrize("name", ["..", "x/y", "", "C:"])
def test_invalid_dataset_id(name: str) -> None:
    with pytest.raises(DatasetError, match="dataset_id"):
        DatasetSpec(name, {}, (1, 1, 3), (("x", "X"),), {"train": 1})
