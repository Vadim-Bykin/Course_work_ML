"""Фаза A на четырёх искусственных RGB. Никаких поставок Э2 и весов."""

import hashlib
import io
import json
import os
import stat
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clip_lab.datasets import DatasetError, iter_images, pilot, storage
from clip_lab.datasets.storage import artifact_names

DATASET = "bloodmnist_224"
SOURCE = "10.5281/zenodo.10519652"
CSV = "splits/train.csv"
NPY = "images/train.npy"
LOCK = "configs/datasets.lock.json"
OUTPUT = "data/pilot-inputs/bloodmnist-train.json"
AUDIT = "audit/validation.json"


def encoded(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_train(root: Path, fault: str = "") -> tuple[pilot._Pins, Path]:
    ids = sorted(
        sha(encoded(["clip-lab-sample-v1", DATASET, SOURCE, "train_images", i])) for i in range(4)
    )
    prefixes = tuple((n, sha(encoded(ids[:n]))) for n in (3, 2))
    array = np.arange(72, dtype=np.uint8).reshape(4, 2, 3, 3)
    header = "row_index,sample_id,split,width,height,content_sha256"
    rows = []
    for i, image in enumerate(array):
        digest = sha(b'["RGB","uint8",2,3,3]' + image.tobytes())
        rows.append([str(i), ids[i], "train", "3", "2", digest])
    if fault == "header":
        header += ",extra"
    if fault == "short":
        rows.pop()
    if fault == "extra":
        rows.append(rows[-1])
    if fault == "order":
        rows[1][1], rows[2][1] = rows[2][1], rows[1][1]
    if fault == "duplicate":
        rows[2][1] = rows[1][1]
    if fault in ("index", "id", "hex", "part", "width", "height", "rgb"):
        pos, value = {
            "index": (0, "03"),
            "id": (1, "f" * 64),
            "hex": (1, ids[-1].upper()),
            "part": (2, "val"),
            "width": (3, "03"),
            "height": (4, "3"),
            "rgb": (5, rows[-1][-1].upper()),
        }[fault]
        rows[-1][pos] = value
    csv = ("\n".join([header, *[",".join(row) for row in rows]]) + "\n").encode()
    if fault == "last":
        array[-1, -1, -1, -1] ^= 1
    if fault == "dtype":
        array = array.astype(np.int16)
    if fault == "shape":
        array = array[:-1]
    if fault == "fortran":
        array = np.asfortranarray(array)
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    npy = buf.getvalue()
    artifacts = dict.fromkeys(artifact_names(["train"]), "1" * 64)
    artifacts.update({CSV: sha(csv), NPY: sha(npy), AUDIT: pilot._AUDIT})
    manifest = {
        "schema_version": 1,
        "id_schema": "clip-lab-sample-v1",
        "dataset_id": DATASET,
        "source": {"version": SOURCE},
        "local_sha256": pilot._LOCAL,
        "partition": {"method": "official"},
        "counts": {"train": 4},
        "shape": [2, 3, 3],
        "dtype": "uint8",
        "layout": "HWC",
        "color": "RGB",
        "audit": {"review_required": True},
        "artifacts": artifacts,
    }
    if fault == "schema":
        manifest["schema_version"] = True
    if fault == "source":
        manifest["source"]["version"] = "other"
    if fault == "archive":
        manifest["local_sha256"] = "0" * 64
    if fault == "partition":
        manifest["partition"]["method"] = "other"
    if fault == "review_required":
        manifest["audit"]["review_required"] = False
    if fault == "audit":
        artifacts[AUDIT] = "2" * 64
    if fault == "layout":
        manifest["layout"] = "CHW"
    version = sha(encoded(manifest))
    manifest["prepared_version"] = version
    if fault == "internal":
        manifest["extra"] = True
    passport = encoded(manifest) + b"\n"
    directory = root / "data/prepared" / DATASET / version
    for name, data in ((CSV, csv), (NPY, npy), ("manifest.json", passport)):
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    prepared = {
        k: manifest[k] for k in ("prepared_version", "local_sha256", "partition", "artifacts")
    }
    review = {
        "prepared_version": version,
        "audit_sha256": artifacts[AUDIT],
        "decision": "retain",
        "reason": "fixture",
    }
    lock = {
        "schema_version": 1,
        "sources": {DATASET: manifest["source"]},
        "prepared": {DATASET: prepared},
        "audit_reviews": {DATASET: review},
    }
    if fault == "lock_schema":
        lock["schema_version"] = True
    if fault == "version":
        prepared["prepared_version"] = "3" * 64
    if fault == "decision":
        review["decision"] = "reject"
    if fault == "review_version":
        review["prepared_version"] = "3" * 64
    if fault == "review_sha":
        review["audit_sha256"] = "3" * 64
    if fault in (CSV, NPY, AUDIT):
        prepared["artifacts"][fault] = "0" * 64
    raw = json.dumps(lock, indent=2).encode() + b"\n"
    (root / LOCK).parent.mkdir()
    (root / LOCK).write_bytes(raw)
    hashes = (sha(raw), sha(raw.replace(b"\n", b"\r\n")))
    return pilot._Pins(version, sha(passport), 4, (2, 3, 3), prefixes, hashes), directory


def test_import_without_data(tmp_path: Path) -> None:
    program = r"""
import sys
sys.path.insert(0,sys.argv[1])
attempts = []
def guard(event, args):
    if event == "open":
        name = str(args[0]).lower().replace("\\","/")
        if name.endswith(("datasets.lock.json","manifest.json",".csv",".npy")) or "/data/" in name:
            attempts.append(name)
            raise PermissionError("data")
sys.addaudithook(guard)
from clip_lab.datasets.pilot import prepare_bloodmnist_train
assert not attempts, attempts
for adapter in ("bloodmnist", "cifar10", "eurosat"):
    assert "clip_lab.datasets." + adapter not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-c", program, str(Path(__file__).resolve().parents[2])],
        cwd=tmp_path,
        check=True,
    )


def test_canonical_and_repeat(tmp_path: Path) -> None:
    pins, directory = make_train(tmp_path)
    target = tmp_path / OUTPUT
    lock = tmp_path / LOCK
    first = pilot._phase_a(tmp_path, pins)
    value = {
        "schema_version": 1,
        "dataset_id": DATASET,
        "source_version": SOURCE,
        "prepared_version": pins.version,
        "split": "train",
        "count": 4,
        "shape": [2, 3, 3],
        "dtype": "uint8",
        "layout": "HWC",
        "color": "RGB",
        "split_sha256": sha((directory / CSV).read_bytes()),
        "images_sha256": sha((directory / NPY).read_bytes()),
    }
    payload = encoded(value) + b"\n"
    assert first.extract == value and first.created and first.rgb_count == 4
    assert target.read_bytes() == payload and first.size_bytes == len(payload)
    assert first.extract_fingerprint == sha(payload[:-1]) != first.file_sha256 == sha(payload)
    assert first.prefixes == dict(pins.prefixes)
    assert first.lock_fingerprint == sha(encoded(json.loads(lock.read_bytes())))
    assert first.manifest_sha256 == pins.manifest_sha256
    assert first.lock_file_sha256 == pins.lock_hashes[0]
    assert len(list(iter_images(directory, "train"))) == 4
    before = target.stat()
    lock.write_bytes(lock.read_bytes().replace(b"\n", b"\r\n"))
    second = pilot._phase_a(tmp_path, pins)
    assert second == replace(first, created=False, lock_file_sha256=pins.lock_hashes[1])
    assert target.stat().st_mtime_ns == before.st_mtime_ns
    assert target.stat().st_ino == before.st_ino
    (directory / NPY).write_bytes((directory / NPY).read_bytes() + b"!")
    with pytest.raises(DatasetError, match="SHA-256 файла images/train.npy"):
        pilot._phase_a(tmp_path, pins)
    assert target.read_bytes() == payload


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "lock_schema",
        "source",
        "archive",
        "partition",
        "layout",
        "internal",
        "version",
        "decision",
        "review_version",
        "review_sha",
        "review_required",
        "audit",
        CSV,
        NPY,
        AUDIT,
        "header",
        "short",
        "extra",
        "index",
        "id",
        "hex",
        "part",
        "width",
        "height",
        "rgb",
        "order",
        "duplicate",
        "dtype",
        "shape",
        "fortran",
        "last",
        "prefix",
        "lock",
        "manifest",
        "csv",
        "npy",
    ],
)
def test_refuse(tmp_path: Path, fault: str) -> None:
    pins, directory = make_train(tmp_path, fault)
    if fault == "prefix":
        pins = replace(pins, prefixes=((3, "0" * 64),))
    if fault in ("lock", "manifest", "csv", "npy"):
        path = {
            "lock": tmp_path / LOCK,
            "manifest": directory / "manifest.json",
            "csv": directory / CSV,
            "npy": directory / NPY,
        }[fault]
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(DatasetError) as caught:
        pilot._phase_a(tmp_path, pins)
    if fault == "last":
        assert "RGB train #3" in str(caught.value)
    if fault == "npy":
        assert "SHA-256 файла images/train.npy" in str(caught.value)
    assert not (tmp_path / OUTPUT).exists()


def test_final_npy_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, directory = make_train(tmp_path)
    original = storage.file_hash
    reads = 0

    def changed(path: Path) -> str:
        nonlocal reads
        if path == directory / NPY:
            reads += 1
            if reads == 2:
                return "0" * 64
        return original(path)

    monkeypatch.setattr(storage, "file_hash", changed)
    with pytest.raises(DatasetError, match="SHA-256 файла images/train.npy"):
        pilot._phase_a(tmp_path, pins)
    assert reads == 2 and not (tmp_path / OUTPUT).exists()


def simulate_stat(monkeypatch: pytest.MonkeyPatch, path: Path, field: int, value: int) -> None:
    lstat = Path.lstat
    fields = list(lstat(path))
    fields[field] = value
    info = os.stat_result(fields)
    monkeypatch.setattr(Path, "lstat", lambda self: info if self == path else lstat(self))


@pytest.mark.parametrize("where", ["lock", "manifest", "csv", "npy", "output"])
def test_hardlink(tmp_path: Path, where: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, directory = make_train(tmp_path)
    target = tmp_path / OUTPUT
    if where == "output":
        target.parent.mkdir()
        target.write_bytes(b"old")
    path = {
        "lock": tmp_path / LOCK,
        "manifest": directory / "manifest.json",
        "csv": directory / CSV,
        "npy": directory / NPY,
        "output": target,
    }[where]
    try:
        (tmp_path / "alias").hardlink_to(path)
    except PermissionError as exc:
        if getattr(exc, "winerror", None) != 5:
            raise
        simulate_stat(monkeypatch, path, stat.ST_NLINK, 2)
    with pytest.raises(DatasetError, match="ссылка"):
        pilot._phase_a(tmp_path, pins)
    assert (target.read_bytes() == b"old") if where == "output" else not target.exists()


@pytest.mark.parametrize("where", ["data", "configs", "splits", "images", "output"])
def test_junction(tmp_path: Path, where: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, directory = make_train(tmp_path)
    target = tmp_path / OUTPUT
    target.parent.mkdir()
    point = {
        "data": tmp_path / "data",
        "configs": tmp_path / "configs",
        "splits": directory / "splits",
        "images": directory / "images",
        "output": target.parent,
    }[where]
    monkeypatch.setattr(Path, "is_junction", lambda self: self == point)
    with pytest.raises(DatasetError, match="каталог"):
        pilot._phase_a(tmp_path, pins)
    assert not target.exists()


def test_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, directory = make_train(tmp_path)
    path = directory / CSV
    original = path.rename(tmp_path / "original")
    try:
        path.symlink_to(original)
    except OSError as exc:
        if getattr(exc, "winerror", None) not in (5, 1314):
            raise
        print("Имитация символической ссылки, WinError", exc.winerror)
        original.rename(path)
        simulate_stat(monkeypatch, path, stat.ST_MODE, stat.S_IFLNK)
    with pytest.raises(DatasetError, match="ссылка"):
        pilot._phase_a(tmp_path, pins)
    assert not (tmp_path / OUTPUT).exists()


@pytest.mark.parametrize("fault", ["existing", "race", "write"])
def test_no_overwrite(tmp_path: Path, fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, _ = make_train(tmp_path)
    target = tmp_path / OUTPUT
    target.parent.mkdir()

    def fail(source, destination):
        if fault == "race":
            target.write_bytes(b"old")
            raise FileExistsError
        raise PermissionError

    if fault == "existing":
        target.write_bytes(b"old")
    elif os.name == "nt":
        monkeypatch.setattr(Path, "rename", fail)
    else:
        monkeypatch.setattr(os, "link", fail)
    with pytest.raises(PermissionError if fault == "write" else DatasetError):
        pilot._phase_a(tmp_path, pins)
    if fault == "write":
        assert not list(target.parent.iterdir())
    else:
        assert list(target.parent.iterdir()) == [target]
        assert target.read_bytes() == b"old"


@pytest.mark.parametrize("fault", ["lf", "crlf", "tracked", "none"])
def test_git_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    pins, _ = make_train(tmp_path)
    raw = (tmp_path / LOCK).read_bytes()
    if fault == "crlf":
        pins = replace(pins, lock_hashes=(sha(raw), sha(raw)))
    monkeypatch.setattr(pilot, "_APPROVED", pins)
    monkeypatch.setattr(pilot, "__file__", str(tmp_path / "clip_lab/datasets/pilot.py"))

    def blob(args, cwd):
        assert cwd == tmp_path and args[-1] == f"{pilot._BASE}:{LOCK}"
        return raw + b" " if fault == "lf" else raw

    def ignored(args, cwd, check):
        assert cwd == tmp_path and check and args[-1] == OUTPUT
        if fault == "tracked":
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "check_output", blob)
    monkeypatch.setattr(subprocess, "run", ignored)
    if fault == "none":
        assert pilot.prepare_bloodmnist_train().created
    else:
        with pytest.raises(DatasetError):
            pilot.prepare_bloodmnist_train()
        assert not (tmp_path / OUTPUT).exists()
