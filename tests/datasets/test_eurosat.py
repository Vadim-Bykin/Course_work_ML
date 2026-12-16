import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clip_lab.datasets import (
    DatasetError,
    EuroSatAdapter,
    PublishedLists,
    build_lock,
    iter_images,
    load_provenance,
    prepare,
    prepare_dataset,
    read_lock,
    splits,
    validate_dataset,
    verify_lock,
)
from clip_lab.datasets.base import fingerprint
from clip_lab.datasets.storage import write_json

from .conftest import miniature


def _synthetic_d03(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare, "read_lock", lambda: {"approved_eurosat_method": "D03"})


def _jpeg(color: int, mode: str = "RGB", size: int = 64, green: int = 60) -> bytes:
    stream = io.BytesIO()
    image = Image.new(mode, (size, size), color if mode == "L" else (color, green, 130))
    image.save(stream, format="JPEG")
    return stream.getvalue()


def _archive(path: Path, issue: str = "") -> EuroSatAdapter:
    adapter = EuroSatAdapter()
    with zipfile.ZipFile(path, "w") as archive:
        for c, (category, _) in enumerate(adapter.spec.classes):
            for i in range(10):
                name = f"{category}/{category}_{i}.jpg"
                # Разводим цвета по двум каналам, чтобы JPEG не создал случайные совпадения.
                data = _jpeg(c * 24, green=20 * i)
                if i == 0 and c == 0:
                    if issue == "category":
                        name = "Other/Other_0.jpg"
                    if issue == "wrong":
                        name = "AnnualCrop/Forest_0.jpg"
                    if issue == "corrupt":
                        data = data[:-10]
                    if issue == "broken":
                        data = b"bad\xff\xd9"
                    if issue == "grayscale":
                        data = _jpeg(1, "L")
                    if issue == "shape":
                        data = _jpeg(1, size=32)
                    if issue == "ambiguous":
                        name = "other/AnnualCrop/AnnualCrop_1.jpg"
                    if issue == "duplicate_content":
                        data = _jpeg(0, green=20)
                archive.writestr("EuroSAT_RGB/" + name, data)
    miniature(adapter, path, {"train": 60, "val": 20, "test": 20})
    return adapter


def _lists(
    root: Path,
    adapter: EuroSatAdapter,
    monkeypatch: pytest.MonkeyPatch,
    issue: str = "",
    *,
    standalone: bool = False,
) -> PublishedLists:
    lists = PublishedLists(None if standalone else root / "google", root / "torchgeo")
    if lists.google is not None:
        lists.google.mkdir()
    lists.torchgeo.mkdir()
    # Искусственный комплект EuroSAT не наследует версии и решения других наборов.
    config = read_lock()
    pins = {
        "schema_version": config["schema_version"],
        "sources": {"eurosat_rgb": adapter.spec.source},
        "approved_eurosat_method": config["approved_eurosat_method"],
        "eurosat_candidate": config["eurosat_candidate"],
        "torchgeo_normalized_sha256": {},
        "prepared": {},
    }
    for part, start, end in (("train", 0, 6), ("val", 6, 8), ("test", 8, 10)):
        names = [f"{label}_{i}.jpg" for label, _ in adapter.spec.classes for i in range(start, end)]
        if part == "test":
            if issue == "unknown":
                names[0] = "Missing_0.jpg"
            if issue == "overlap":
                names[0] = "AnnualCrop_0.jpg"
            if issue == "repeat":
                names[0] = names[1]
            if issue == "missing":
                names.pop()
        name = f"eurosat-{part}.txt"
        data = "\n".join(names).encode()
        (lists.torchgeo / name).write_bytes(data)
        pins["eurosat_candidate"]["mirror_sha256"][part] = hashlib.sha256(data).hexdigest()
        pins["torchgeo_normalized_sha256"][part] = fingerprint(sorted(names))
        if lists.google is None:
            continue
        if issue == "mismatch":
            names[0] = "Changed_0.jpg"
        (lists.google / name).write_bytes(
            ("\ufeff  " + "\r\n".join(reversed(names)) + "  \r\n").encode()
        )
    if issue == "checksum":
        (lists.torchgeo / "eurosat-test.txt").write_bytes(b"bad")
    monkeypatch.setattr(splits, "read_lock", lambda: pins)
    return lists


def test_torchgeo_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source)
    lists = _lists(tmp_path, adapter, monkeypatch, standalone=True)
    path = prepare_dataset(adapter, source, tmp_path, lists=lists)
    manifest = validate_dataset(path, adapter.spec)
    partition = manifest["partition"]
    assert partition["source"] == "TorchGeo" and partition["method"] == "torchgeo-published"
    assert partition["google_verification"] == {"performed": False, "reason": "HTTP 403"}
    assert not (tmp_path / "google").exists()
    for part, file in partition["files"].items():
        assert not any(key.startswith("google") for key in file)
        assert file["torchgeo_local_sha256"] == partition["pins"]["mirror_sha256"][part]
        assert partition["pins"]["revision"] in file["torchgeo_url"]
    expected = {"eurosat_rgb": adapter.spec}
    pins = splits.read_lock()
    lock = build_lock(pins, [path], expected=expected)
    verify_lock(lock, [path], expected=expected)
    for operation in (build_lock, verify_lock):
        with pytest.raises(DatasetError, match="состав списков TorchGeo"):
            operation(dict(lock, torchgeo_normalized_sha256={}), [path], expected=expected)
        with pytest.raises(DatasetError, match="не согласован"):
            operation(
                dict(lock, approved_eurosat_method="google-research"), [path], expected=expected
            )
    partition["google_verification"]["performed"] = True
    manifest.pop("prepared_version")
    version = fingerprint(manifest)
    write_json(path / "manifest.json", dict(manifest, prepared_version=version))
    with pytest.raises(DatasetError, match="паспорт TorchGeo"):
        validate_dataset(path.rename(path.parent / version), adapter.spec)


@pytest.mark.parametrize(
    "issue", ["unknown", "overlap", "repeat", "missing", "checksum", "unapproved", "normalized"]
)
def test_torchgeo_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, issue: str) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source)
    lists = _lists(tmp_path, adapter, monkeypatch, issue, standalone=True)
    if issue == "unapproved":
        splits.read_lock().pop("approved_eurosat_method")
    if issue == "normalized":
        splits.read_lock()["torchgeo_normalized_sha256"]["train"] = "0" * 64
    with pytest.raises(DatasetError):
        prepare_dataset(adapter, source, tmp_path, lists=lists)
    assert not (tmp_path / "prepared").exists()


def test_published_and_d03(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source, "duplicate_content")
    lists = _lists(tmp_path, adapter, monkeypatch)
    path = prepare_dataset(adapter, source, tmp_path, lists=lists)
    info = validate_dataset(path)
    assert info["counts"] == adapter.spec.counts
    pins = info["partition"]["pins"]
    assert len(pins["revision"]) == 40
    part = info["partition"]["files"]["test"]
    assert part["google_local_sha256"] != part["torchgeo_local_sha256"]
    assert part["torchgeo_local_sha256"] == pins["mirror_sha256"]["test"]
    assert (
        part["google_url"].startswith(pins["primary"]) and pins["revision"] in part["torchgeo_url"]
    )
    provenance = {r["sample_id"]: r for r in load_provenance(path)}
    assert len(provenance) == 100
    assert {r["source_index"] for r in provenance.values()} == {"0", "1"}
    for sample in iter_images(path, "test"):
        assert provenance[sample.sample_id]["source_locator"].endswith(("_8.jpg", "_9.jpg"))
        assert sample.image.shape == (64, 64, 3)
        name = provenance[sample.sample_id]["source_locator"]
        expected_green = 160 if name.endswith("_8.jpg") else 180
        assert np.allclose(sample.image[0, 0, 1:], [expected_green, 130], atol=2)
    _synthetic_d03(monkeypatch)
    fallback = prepare_dataset(adapter, source, tmp_path, d03=True)
    metadata = validate_dataset(fallback)
    assert metadata["counts"] == {"train": 70, "val": 15, "test": 15}
    assert metadata["class_counts"]["train"] == [7] * 10
    assert metadata["partition"]["random_state"] == [42, 42]
    assert fallback.name != path.name
    assert {r["sample_id"] for r in load_provenance(fallback)} == set(provenance)
    assert prepare_dataset(adapter, source, tmp_path, d03=True) == fallback


def test_d03_canonical() -> None:
    labels = {f"{i:04d}": i % 10 for i in range(200)}
    a = splits.stratified_split(labels)
    assert a == splits.stratified_split(dict(reversed(labels.items())))
    assert list(a.by_id) == sorted(labels)
    for part, n in [("train", 14), ("val", 3), ("test", 3)]:
        assert sum(labels[i] == 0 and p == part for i, p in a.by_id.items()) == n


@pytest.mark.parametrize("method", ["google-research", "D03"])
def test_lock_requires_specific_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source)
    lists = _lists(tmp_path, adapter, monkeypatch)
    if method == "D03":
        _synthetic_d03(monkeypatch)
    options = {"lists": lists} if method == "google-research" else {"d03": True}
    path = prepare_dataset(adapter, source, tmp_path, **options)
    info = validate_dataset(path)
    assert info["partition"]["method"] == method
    expected = {"eurosat_rgb": adapter.spec}
    pins = {
        "schema_version": 1,
        "sources": {"eurosat_rgb": adapter.spec.source},
        "eurosat_candidate": splits.read_lock()["eurosat_candidate"],
    }
    with pytest.raises(DatasetError, match="не согласован"):
        build_lock(pins, [path], expected=expected)
    lock = build_lock(dict(pins, approved_eurosat_method=method), [path], expected=expected)
    verify_lock(lock, [path], expected=expected)
    other = "D03" if method == "google-research" else "google-research"
    for operation in (build_lock, verify_lock):
        with pytest.raises(DatasetError, match="не согласован"):
            operation(dict(lock, approved_eurosat_method=other), [path], expected=expected)


@pytest.mark.parametrize("approved", [None, "google-research"])
def test_d03_without_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, approved: str | None
) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source)
    monkeypatch.setattr(prepare, "read_lock", lambda: {"approved_eurosat_method": approved})
    with pytest.raises(DatasetError, match="отдельного согласования"):
        prepare_dataset(adapter, source, tmp_path, d03=True)
    assert not (tmp_path / "staging").exists()


@pytest.mark.parametrize("change", ["seed", "ratio", "method"])
def test_changed_d03_metadata(tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "rgb.zip"
    adapter = _archive(source)
    _synthetic_d03(monkeypatch)
    path = prepare_dataset(adapter, source, tmp_path, d03=True)
    info = validate_dataset(path)
    field, value = {
        "seed": ("random_state", [42, 17]),
        "ratio": ("test_size", [0.2, 0.5]),
        "method": ("method", "unknown"),
    }[change]
    info["partition"][field] = value
    info.pop("prepared_version")
    version = fingerprint(info)
    write_json(path / "manifest.json", dict(info, prepared_version=version))
    path = path.rename(path.parent / version)
    with pytest.raises(DatasetError, match="разбиения"):
        validate_dataset(path, adapter.spec)


@pytest.mark.parametrize(
    "issue", ["category", "wrong", "corrupt", "broken", "grayscale", "shape", "ambiguous"]
)
def test_bad_eurosat(tmp_path: Path, issue: str) -> None:
    source = tmp_path / "bad.zip"
    adapter = _archive(source, issue)
    with pytest.raises(DatasetError):
        list(adapter.iter_records(source))


@pytest.mark.parametrize(
    "issue", ["unknown", "overlap", "repeat", "missing", "mismatch", "checksum", "absent"]
)
def test_no_automatic_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, issue: str) -> None:
    source = tmp_path / "bad.zip"
    adapter = _archive(source)
    lists = None if issue == "absent" else _lists(tmp_path, adapter, monkeypatch, issue)
    with pytest.raises(DatasetError):
        prepare_dataset(adapter, source, tmp_path, lists=lists)
    assert not (tmp_path / "prepared").exists()
