import io
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

from clip_lab.datasets import (
    BloodMnistAdapter,
    Cifar10Adapter,
    DatasetError,
    iter_images,
    load_references,
    prepare_dataset,
    validate_dataset,
)

from .conftest import miniature


def _cifar(path: Path, issue: str = "") -> Cifar10Adapter:
    adapter = Cifar10Adapter()
    labels = [name for name, _ in adapter.spec.classes]
    if issue == "dictionary":
        labels.reverse()
    names = [f"data_batch_{i}.bin" for i in range(1, 6)] + ["test_batch.bin"]
    files = {"batches.meta.txt": "\n".join(labels).encode("ascii")}
    if issue == "supplier":
        files["batches.meta.txt"] += b"\n\n"
    if issue == "blank_inside":
        files["batches.meta.txt"] = files["batches.meta.txt"].replace(b"bird\n", b"bird\n\n")
    if issue == "extra_blank":
        files["batches.meta.txt"] += b"\n\n\n"
    if issue == "extra_class":
        files["batches.meta.txt"] += b"\nother\n\n"
    for part, name in enumerate(names):
        files[name] = b"".join(
            bytes([i]) + bytes([part]) * 1024 + bytes([i]) * 1024 + bytes([101]) * 1024
            for i in range(10)
        )
    if issue == "truncated":
        files[names[-1]] = files[names[-1]][:-1]
    if issue == "label":
        files[names[0]] = b"\xff" + files[names[0]][1:]
    if issue == "missing":
        files.pop(names[2])
    if issue == "traversal":
        files["../bad"] = b"bad"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo("cifar-10-batches-bin/" + name)
            entry.size = len(data)
            if issue == "link" and name == names[0]:
                entry.type = tarfile.SYMTYPE
                entry.linkname = "elsewhere"
                entry.size = 0
            archive.addfile(entry, io.BytesIO(data))
    miniature(adapter, path, {"train": 50, "test": 10})
    return adapter


@pytest.mark.parametrize("layout", ["", "supplier"])
def test_cifar10(tmp_path: Path, layout: str) -> None:
    source = tmp_path / "binary.tar.gz"
    adapter = _cifar(source, layout)
    path = prepare_dataset(adapter, source, tmp_path)
    assert validate_dataset(path)["counts"] == {"train": 50, "test": 10}
    assert not (path / "images/val.npy").exists()
    for part in adapter.spec.counts:
        labels = load_references(path, part)
        for sample in iter_images(path, part):
            label = labels[sample.sample_id]
            batch = int(sample.image[0, 0, 0])
            assert (batch == 5) == (part == "test")
            assert np.all(sample.image == [batch, label, 101])


@pytest.mark.parametrize(
    "issue",
    [
        "dictionary",
        "truncated",
        "label",
        "missing",
        "traversal",
        "link",
        "blank_inside",
        "extra_blank",
        "extra_class",
    ],
)
def test_bad_cifar(tmp_path: Path, issue: str) -> None:
    path = tmp_path / "bad.tar.gz"
    adapter = _cifar(path, issue)
    with pytest.raises(DatasetError):
        list(adapter.iter_records(path))


def _blood() -> dict[str, np.ndarray]:
    arrays = {}
    for i, part in enumerate(("train", "val", "test")):
        arrays[part + "_images"] = np.zeros((8, 224, 224, 3), dtype=np.uint8)
        arrays[part + "_images"][:, :, :, 0] = i
        arrays[part + "_images"][:, :, :, 2] = np.arange(8)[:, None, None]
        arrays[part + "_labels"] = np.arange(8, dtype=np.uint8).reshape(-1, 1)
    return arrays


def test_blood(tmp_path: Path) -> None:
    source = tmp_path / "blood.npz"
    np.savez_compressed(source, **_blood())
    adapter = BloodMnistAdapter()
    miniature(adapter, source, {"train": 8, "val": 8, "test": 8})
    path = prepare_dataset(adapter, source, tmp_path)
    for i, part in enumerate(("train", "val", "test")):
        labels = load_references(path, part)
        for sample in iter_images(path, part):
            assert sample.image.shape == (224, 224, 3)
            assert np.all(sample.image == [i, 0, labels[sample.sample_id]])


@pytest.mark.parametrize(
    "issue",
    [
        "resolution",
        "channels",
        "float",
        "object",
        "fortran",
        "length",
        "label_type",
        "label_range",
        "missing",
        "extra",
        "header",
        "oversized_header",
        "duplicate",
    ],
)
def test_bad_blood_fails_before_first_image(tmp_path: Path, issue: str) -> None:
    arrays = _blood()
    key = "test_images"
    if issue == "resolution":
        arrays[key] = arrays[key][:, :28, :28]
    if issue == "channels":
        arrays[key] = arrays[key][:, :, :, 0]
    if issue == "float":
        arrays[key] = arrays[key].astype(np.float32)
    if issue == "object":
        arrays["test_labels"] = arrays["test_labels"].astype(object)
    if issue == "fortran":
        arrays[key] = np.asfortranarray(arrays[key])
    if issue == "label_type":
        arrays["test_labels"] = arrays["test_labels"].astype(float)
    if issue == "label_range":
        arrays["train_labels"][0] = 8
    if issue == "missing":
        arrays.pop(key)
    if issue == "extra":
        arrays["extra"] = np.array([1])
    path = tmp_path / "bad.npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for name, arr in arrays.items():
            data = io.BytesIO()
            np.save(data, arr)
            raw = data.getvalue()
            if name == key and issue == "length":
                raw = raw[:-4]
            if name == key and issue == "header":
                raw = b"not an npy"
            if name == key and issue == "oversized_header":
                raw = b"\x93NUMPY\x02\x00" + (2**32 - 1).to_bytes(4, "little")
            zip_file.writestr(name + ".npy", raw)
        if issue == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                zip_file.writestr("train_images.npy", b"bad")
    adapter = BloodMnistAdapter()
    miniature(adapter, path, {"train": 8, "val": 8, "test": 8})
    with pytest.raises(DatasetError):
        next(adapter.iter_records(path))
