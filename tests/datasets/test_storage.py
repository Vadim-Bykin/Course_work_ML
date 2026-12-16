import hashlib
import json
import shutil
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from clip_lab.datasets import (
    BloodMnistAdapter,
    Cifar10Adapter,
    DatasetError,
    EuroSatAdapter,
    ImageSample,
    build_lock,
    iter_images,
    load_classes,
    load_provenance,
    load_references,
    prepare_dataset,
    read_lock,
    validate_dataset,
    verify_lock,
)
from clip_lab.datasets.base import fingerprint
from clip_lab.datasets.integrity import file_hash
from clip_lab.datasets.storage import write_json
from scripts import prepare_datasets


def test_full_synthetic_roundtrip(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    path = prepare_dataset(adapter, source, tmp_path)
    assert source.read_bytes() == b"synthetic-input"
    assert validate_dataset(path, adapter.spec)["counts"] == {"train": 6, "val": 3, "test": 3}
    assert load_classes(path) == adapter.spec.classes
    assert len(list(load_provenance(path))) == 12
    all_ids = set()
    for part, size in adapter.spec.counts.items():
        labels = load_references(path, part)
        items = list(iter_images(path, part))
        assert len(items) == size
        assert [x.sample_id for x in items] == sorted(labels)
        for sample in items:
            assert sample.sample_id not in all_ids
            all_ids.add(sample.sample_id)
            i = int(sample.image[0, 0, 0])
            assert sample.sample_id == adapter.spec.sample_id(("source", i))
            assert labels[sample.sample_id] == i % 3
            assert sample.image.shape == (4, 7, 3) and sample.image.dtype == np.uint8
            assert isinstance(sample.image, np.memmap) and not sample.image.flags.writeable
    assert source.parent.name not in (path / "manifest.json").read_text(encoding="utf-8")
    assert not list((tmp_path / "staging").iterdir())


def test_canonical_identity_and_serialization(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    expected = hashlib.sha256(b'["clip-lab-sample-v1","synthetic","v1","source",0]').hexdigest()
    assert adapter.spec.sample_id(("source", 0)) == expected
    path = prepare_dataset(adapter, source, tmp_path)
    assert (
        path / "classes.csv"
    ).read_bytes() == b"class_id,source_name,display_name\n0,a,A\n1,b,B\n2,c,C\n"
    raw = (path / "manifest.json").read_bytes()
    assert (
        raw
        == json.dumps(
            json.loads(raw), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
        + b"\n"
    )


def test_cli_synthetic(
    synthetic, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    adapter, source = synthetic
    monkeypatch.setitem(prepare_datasets._ADAPTERS, "synthetic", lambda: adapter)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_datasets", "prepare", "synthetic", str(source), "--root", str(tmp_path)],
    )
    prepare_datasets.main()
    path = Path(capsys.readouterr().out.strip())
    assert validate_dataset(path)["dataset_id"] == "synthetic"
    monkeypatch.setattr(sys, "argv", ["prepare_datasets", "validate", str(path)])
    prepare_datasets.main()
    result = capsys.readouterr()
    assert path.name in result.out and "техническая целостность" in result.err


def test_interrupted_validation(synthetic, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from clip_lab.datasets import storage

    adapter, source = synthetic

    def interrupt(path: Path, expected: object) -> None:
        raise DatasetError("Прервано")

    monkeypatch.setattr(storage, "validate_dataset", interrupt)
    with pytest.raises(DatasetError, match="Прервано"):
        prepare_dataset(adapter, source, tmp_path)
    assert not (tmp_path / "prepared").exists()
    stage = next((tmp_path / "staging").rglob("manifest.json")).parent
    with pytest.raises(DatasetError, match="не опубликована"):
        list(iter_images(stage, "test"))


def test_label_isolation(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    path = prepare_dataset(adapter, source, tmp_path)
    before = list(iter_images(path, "test"))
    assert [f.name for f in fields(ImageSample)] == ["sample_id", "image"]
    assert all(len(s.sample_id) == 64 and "hidden" not in s.sample_id for s in before)
    listing = (path / "splits/test.csv").read_bytes()
    assert b"class" not in listing and b"hidden" not in listing
    (path / "references/test.csv").rename(path / "private.csv")
    (path / "audit").rename(path / "private")
    after = list(iter_images(path, "test"))
    for left, right in zip(before, after, strict=True):
        assert left.sample_id == right.sample_id
        np.testing.assert_array_equal(left.image, right.image)
    with pytest.raises(DatasetError):
        load_references(path, "test")


def test_reproducibility_and_lock(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    copy = tmp_path / "other" / "renamed"
    copy.parent.mkdir()
    shutil.copyfile(source, copy)
    a = prepare_dataset(adapter, source, tmp_path, code_revision="first")
    run = (a / "run.json").read_bytes()
    adapter.reverse = True
    b = prepare_dataset(adapter, copy, copy.parent, code_revision="second")
    assert a.name == b.name
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()
    assert run != (b / "run.json").read_bytes()
    assert prepare_dataset(adapter, copy, tmp_path) == a
    assert (a / "run.json").read_bytes() == run
    pins = {"schema_version": 1, "sources": {"synthetic": adapter.spec.source}, "prepared": {}}
    expected = {"synthetic": adapter.spec}
    with pytest.raises(DatasetError):
        verify_lock(pins, [a])
    lock = build_lock(pins, [a], expected=expected)
    file = tmp_path / "lock.json"
    file.write_text(json.dumps(lock), encoding="utf-8")
    verify_lock(read_lock(file), [b], expected=expected)
    lock["prepared"]["synthetic"]["artifacts"]["classes.csv"] = "incorrect"
    with pytest.raises(DatasetError, match="Несовпадение"):
        verify_lock(lock, [b], expected=expected)


@pytest.mark.parametrize(
    "mode,match",
    [
        ("repeat", "Повтор"),
        ("missing", "Неполная"),
        ("float", "RGB"),
        ("conflict", "Конфликт меток"),
        ("bad_split", "численность"),
    ],
)
def test_failure_never_publishes(synthetic, tmp_path: Path, mode: str, match: str) -> None:
    adapter, source = synthetic
    adapter.mode = mode
    with pytest.raises(DatasetError, match=match):
        prepare_dataset(adapter, source, tmp_path)
    assert not (tmp_path / "prepared").exists()
    assert list((tmp_path / "staging").glob("*/pending"))
    if mode == "conflict":
        report = next((tmp_path / "staging").rglob("validation.json"))
        assert json.loads(report.read_bytes())["conflicting_sets"] == 1


@pytest.mark.parametrize("mode", ["duplicate", "overlap"])
def test_audit(synthetic, tmp_path: Path, mode: str) -> None:
    adapter, source = synthetic
    adapter.mode = mode
    path = prepare_dataset(adapter, source, tmp_path)
    report = json.loads((path / "audit/validation.json").read_bytes())
    assert report["review_required"] and not report["independence_established"]
    assert report["exact_duplicate_sets"] == int(mode == "duplicate")
    assert report["groups_in_multiple_splits"] == int(mode == "overlap")
    assert len({r["sample_id"] for r in load_provenance(path)}) == 12
    assert len(list(iter_images(path, "test"))) == 3
    assert validate_dataset(path)["audit"] == report
    expected = {"synthetic": adapter.spec}
    pins = {"schema_version": 1, "sources": {"synthetic": adapter.spec.source}}
    with pytest.raises(DatasetError, match="Требуется решение"):
        build_lock(pins, [path], expected=expected)
    original = (path / "manifest.json").read_bytes()
    review = {
        "prepared_version": path.name,
        "audit_sha256": hashlib.sha256((path / "audit/validation.json").read_bytes()).hexdigest(),
        "decision": "retain",
        "reason": f"Искусственное совпадение {mode} задано тестом. Сохраняем 12 записей.",
    }
    pins["audit_reviews"] = {"synthetic": review}
    lock = build_lock(pins, [path], expected=expected)
    verify_lock(lock, [path], expected=expected)
    assert (path / "manifest.json").read_bytes() == original
    assert validate_dataset(path)["audit"]["review_required"]
    for bad in (
        {},
        {"another": review},
        {"synthetic": dict(review, prepared_version="0" * 64)},
        {"synthetic": dict(review, audit_sha256="0" * 64)},
        {"synthetic": dict(review, decision="reject")},
        {"synthetic": dict(review, reason="  ")},
    ):
        invalid = dict(lock, audit_reviews=bad)
        for operation in (build_lock, verify_lock):
            with pytest.raises(DatasetError, match="аудит"):
                operation(invalid, [path], expected=expected)


@pytest.mark.parametrize("mode,name", [("duplicate", "duplicates.csv"), ("overlap", "groups.csv")])
def test_missing_audit_row_with_updated_hash(
    synthetic, tmp_path: Path, mode: str, name: str
) -> None:
    adapter, source = synthetic
    adapter.mode = mode
    path = prepare_dataset(adapter, source, tmp_path)
    manifest = validate_dataset(path)
    target = path / "audit" / name
    target.write_bytes(b"".join(target.read_bytes().splitlines(keepends=True)[:-1]))
    manifest["artifacts"]["audit/" + name] = file_hash(target)
    manifest.pop("prepared_version")
    version = fingerprint(manifest)
    write_json(path / "manifest.json", dict(manifest, prepared_version=version))
    with pytest.raises(DatasetError, match="Строки"):
        validate_dataset(path.rename(path.parent / version))


def test_review_cannot_override_conflicting_pixels(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    adapter.mode = "duplicate"
    path = prepare_dataset(adapter, source, tmp_path)
    manifest = validate_dataset(path)
    # Меняем классы по кругу, сохраняя мощности классов и порядок идентификаторов.
    refs = load_references(path, "test")
    file = path / "references/test.csv"
    file.write_text(
        "sample_id,class_id\n"
        + "".join(f"{sid},{(label + 1) % 3}\n" for sid, label in refs.items()),
        encoding="utf-8",
        newline="",
    )
    manifest["artifacts"]["references/test.csv"] = file_hash(file)
    manifest.pop("prepared_version")
    version = fingerprint(manifest)
    write_json(path / "manifest.json", dict(manifest, prepared_version=version))
    path = path.rename(path.parent / version)
    review = {
        "decision": "retain",
        "reason": "Искусственное решение для отрицательной проверки",
        "prepared_version": version,
        "audit_sha256": file_hash(path / "audit/validation.json"),
    }
    pins = {
        "schema_version": 1,
        "sources": {"synthetic": adapter.spec.source},
        "audit_reviews": {"synthetic": review},
    }
    with pytest.raises(DatasetError, match="Конфликт меток"):
        build_lock(pins, [path], expected={"synthetic": adapter.spec})


@pytest.mark.parametrize("status", ["metadata_unavailable", "insufficient_metadata"])
def test_missing_groups_are_a_limitation(
    synthetic, tmp_path: Path, status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter, source = synthetic
    records = adapter.iter_records

    def incomplete(archive: Path):
        for i, record in enumerate(records(archive)):
            yield replace(
                record, group_id="g0" if i == 0 and status == "insufficient_metadata" else None
            )

    monkeypatch.setattr(adapter, "iter_records", incomplete)
    path = prepare_dataset(adapter, source, tmp_path)
    report = validate_dataset(path)["audit"]
    assert report["group_status"] == status and not report["independence_established"]
    pins = {"schema_version": 1, "sources": {"synthetic": adapter.spec.source}}
    expected = {"synthetic": adapter.spec}
    lock = build_lock(pins, [path], expected=expected)
    assert "audit_reviews" not in lock
    verify_lock(lock, [path], expected=expected)


@pytest.mark.parametrize(
    "case,match",
    [
        ("size", "количество объектов"),
        ("classes", "словарь"),
        ("order", "словарь"),
        ("shape", "разрешение"),
        ("counts", "Размеры частей"),
        ("parts", "Размеры частей"),
        ("source", "источник"),
        ("id", "dataset_id"),
    ],
)
def test_consistent_version_against_wrong_spec(
    synthetic, tmp_path: Path, case: str, match: str
) -> None:
    adapter, source = synthetic
    path = prepare_dataset(adapter, source, tmp_path)
    spec = adapter.spec
    pins = {"schema_version": 1, "sources": {"synthetic": spec.source}}
    assert validate_dataset(path)["prepared_version"] == path.name
    lock = build_lock(pins, [path], expected={"synthetic": spec})
    changes = {
        "size": dict(counts={"train": 7, "val": 3, "test": 3}),
        "classes": dict(classes=spec.classes[:-1]),
        "order": dict(classes=spec.classes[::-1]),
        "shape": dict(shape=(7, 4, 3)),
        "counts": dict(counts={"train": 3, "val": 6, "test": 3}),
        "parts": dict(counts={"train": 9, "test": 3}),
        "source": dict(source=dict(spec.source, version="v2")),
        "id": dict(dataset_id="other"),
    }
    expected = {"synthetic": replace(spec, **changes[case])}
    for operation in (build_lock, verify_lock):
        with pytest.raises(DatasetError, match=match):
            operation(lock, [path], expected=expected)


def test_default_specs_are_independent(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    official = Cifar10Adapter.spec
    adapter.spec = replace(adapter.spec, dataset_id=official.dataset_id)
    path = prepare_dataset(adapter, source, tmp_path)
    # Подмена источника сразу в паспорте и переданном lock не меняет спецификацию адаптера.
    manifest = validate_dataset(path)
    assert manifest["counts"] != official.counts
    pins = read_lock()
    pins["sources"][official.dataset_id] = adapter.spec.source
    with pytest.raises(DatasetError, match="источник"):
        build_lock(pins, [path])
    assert {
        cls.spec.dataset_id: cls.spec.size
        for cls in (Cifar10Adapter, EuroSatAdapter, BloodMnistAdapter)
    } == {"cifar10": 60000, "eurosat_rgb": 27000, "bloodmnist_224": 17092}


@pytest.mark.parametrize(
    "key,method",
    [
        ("cifar10", "D03"),
        ("bloodmnist_224", "D03"),
        ("synthetic", "other"),
    ],
)
def test_disallowed_protocol(synthetic, tmp_path: Path, key: str, method: str) -> None:
    adapter, source = synthetic
    adapter.spec = replace(adapter.spec, dataset_id=key)
    path = prepare_dataset(adapter, source, tmp_path)
    manifest = validate_dataset(path)
    manifest["partition"]["method"] = method
    manifest.pop("prepared_version")
    version = fingerprint(manifest)
    write_json(path / "manifest.json", dict(manifest, prepared_version=version))
    path = path.rename(path.parent / version)
    with pytest.raises(DatasetError, match="метод разбиения"):
        build_lock(
            {"schema_version": 1, "sources": {key: adapter.spec.source}},
            [path],
            expected={key: adapter.spec},
        )


def test_reordered_pixels(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    path = prepare_dataset(adapter, source, tmp_path)
    file = path / "images/test.npy"
    data = np.load(file, allow_pickle=False)
    data[[0, 1]] = data[[1, 0]]
    np.save(file, data, allow_pickle=False)
    with pytest.raises(DatasetError, match="Несовпадение RGB test #0"):
        validate_dataset(path)
    with pytest.raises(DatasetError, match="SHA-256"):
        list(iter_images(path, "test"))
    with pytest.raises(DatasetError):
        prepare_dataset(adapter, source, tmp_path)
    assert np.array_equal(data, np.load(file, allow_pickle=False))


@pytest.mark.parametrize(
    "name", ["references/train.csv", "splits/val.csv", "classes.csv", "audit/provenance.csv"]
)
def test_changed_artifact(synthetic, tmp_path: Path, name: str) -> None:
    adapter, source = synthetic
    path = prepare_dataset(adapter, source, tmp_path)
    (path / name).write_bytes(b"wrong")
    with pytest.raises(DatasetError, match="SHA-256"):
        validate_dataset(path)


def test_missing_or_incompatible(synthetic, tmp_path: Path) -> None:
    adapter, source = synthetic
    with pytest.raises(DatasetError):
        list(iter_images(tmp_path / "absent", "train"))
    assert not (tmp_path / "absent").exists()
    path = prepare_dataset(adapter, source, tmp_path)
    with pytest.raises(DatasetError, match="поставка"):
        validate_dataset(path, replace(adapter.spec, classes=adapter.spec.classes[::-1]))
    file = path / "manifest.json"
    file.write_bytes(b'{"schema_version":-1}')
    with pytest.raises(DatasetError, match="версия"):
        validate_dataset(path)
    source.write_bytes(b"wrong")
    with pytest.raises(DatasetError, match="MD5"):
        prepare_dataset(adapter, source, tmp_path)
