"""B2. Независимые суммы и малые входы без разметки."""

import errno
import hashlib
import json
import stat
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from clip_lab.artifacts import classify_error
from clip_lab.datasets import DatasetError, storage
from clip_lab.datasets import pilot_input as gate

from .test_pilot import simulate_stat

ROOT = Path(__file__).absolute().parents[2]
PROFILE = "configs/pilot.json"
EXTRACT = "data/pilot-inputs/bloodmnist-train.json"
VERSION = "7266c017c6fb36a9c95bd37298e24b990b70adacfdbc26933468680932a6664a"
BASE = f"data/prepared/bloodmnist_224/{VERSION}"
CSV = BASE + "/splits/train.csv"
NPY = BASE + "/images/train.npy"
INPUTS = (PROFILE, EXTRACT, CSV, NPY)
PIN = "14bbea40896f0472b536a9b398ee30fead5011289849edf96be131c06f0e65b7"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_inputs(root: Path, fault="") -> str:
    for name in INPUTS:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
    pixels = np.arange(130 * 2 * 3 * 3, dtype=np.uint8).reshape(130, 2, 3, 3)
    ids = [f"{i:064x}" for i in range(130)]
    rows = [
        [str(i), sid, "train", "3", "2", sha(b'["RGB","uint8",2,3,3]' + im.tobytes())]
        for i, (sid, im) in enumerate(zip(ids, pixels, strict=True))
    ]
    header = "row_index,sample_id,split,width,height,content_sha256"
    if fault == "header":
        header += "x"
    if fault == "short":
        rows.pop()
    if fault == "extra":
        rows.append(rows[-1])
    if fault in ("index", "id", "split", "width", "height", "digest"):
        rows[-1][("index", "id", "split", "width", "height", "digest").index(fault)] = "A" * 64
    if fault in ("duplicate", "order"):
        rows[-1][1] = ids[-2 if fault == "duplicate" else -3]
    if fault == "rgb":
        rows[1][5] = "0" * 64
    if fault == "dtype":
        pixels = pixels.astype(np.int8)
    if fault == "shape":
        pixels = pixels[:-1]
    if fault == "fortran":
        pixels = np.asfortranarray(pixels)
    np.save(root / NPY, pixels)
    if fault == "trailing":
        with (root / NPY).open("ab") as f:
            f.write(b"x")
    data = "\n".join([header, *[",".join(row) for row in rows]]) + "\n"
    (root / CSV).write_bytes(data.encode())
    value = dict(
        schema_version=1,
        dataset_id="bloodmnist_224",
        source_version="10.5281/zenodo.10519652",
        prepared_version=VERSION,
        split="train",
        count=130,
        shape=[2, 3, 3],
        dtype="uint8",
        layout="HWC",
        color="RGB",
        split_sha256=sha(data.encode()),
        images_sha256=sha((root / NPY).read_bytes()),
    )
    (root / EXTRACT).write_bytes(encode(value) + b"\n")
    profile = json.loads((ROOT / PROFILE).read_bytes())
    assert sha(encode(profile)) == PIN
    profile.update(
        verified_part_sha256=sha(encode(value)),
        ids_sha256=sha(encode(ids[:128])),
        tail_ids_sha256=sha(encode(ids[:127])),
    )
    if fault in ("ids_sha256", "tail_ids_sha256"):
        profile[fault] = "0" * 64
    (root / PROFILE).write_bytes(encode(profile) + b"\r\n")
    return sha(encode(profile))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "_ROOT", tmp_path)
    monkeypatch.setattr(gate, "_COUNT", 130)
    monkeypatch.setattr(gate, "_SHAPE", (2, 3, 3))
    return tmp_path


def metadata(pin):
    return gate.verify_pilot_metadata(expected_profile_sha256=pin)


def test_metadata_only(tree):
    pin = make_inputs(tree)
    for name in (CSV, NPY):
        (tree / name).unlink()
    part = metadata(pin)
    assert part.shape == (2, 3, 3) and part.directory == tree / BASE
    assert part.extract_file_sha256 == sha((tree / EXTRACT).read_bytes()) != part.extract_sha256
    for bad in (replace(part, root=ROOT), {}, True, None):
        with pytest.raises(DatasetError, match="подтверждения"):
            gate._check_context(bad)


def update(tree, name, **changes):
    obj = json.loads((tree / name).read_bytes())
    obj.update(changes)
    (tree / name).write_bytes(encode(obj) + b"\n")
    return sha(encode(obj))


@pytest.mark.parametrize(
    "name,changes",
    [
        (PROFILE, {"verified_part": "../x"}),
        (PROFILE, {"verified_part": "C:/x"}),
        (PROFILE, {"model_config": "../model.json"}),
        (PROFILE, {"seed": False}),
        (PROFILE, {"schema_version": True}),
        (PROFILE, {"compare_cpu": 1}),
        (PROFILE, {"batch_size": 32.0}),
        (PROFILE, {"extra": {}}),
        (PROFILE, {"count": True}),
        (PROFILE, {"split": "test"}),
        (PROFILE, {"ram": {"method": "windows_working_set", "interval_ms": 10, "x": 1}}),
        (PROFILE, {"ids_sha256": "F" * 64}),
        (EXTRACT, {"schema_version": True}),
        (EXTRACT, {"shape": [2.0, 3, 3]}),
        (EXTRACT, {"split": "val"}),
        (EXTRACT, {"prepared_version": "f" * 64}),
        (EXTRACT, {"source_version": "wrong"}),
        (EXTRACT, {"dataset_id": "other"}),
        (EXTRACT, {"count": 130.0}),
        (EXTRACT, {"color": "BGR"}),
        (EXTRACT, {"ids": []}),
        (EXTRACT, {"labels": []}),
        (EXTRACT, {"split_sha256": "g" * 64}),
        (EXTRACT, {"images_sha256": None}),
    ],
)
def test_bad_schema(tree, name, changes):
    make_inputs(tree)
    pin = update(tree, name, **changes)
    if name == EXTRACT:
        pin = update(tree, PROFILE, verified_part_sha256=pin)
    with pytest.raises(DatasetError) as caught:
        metadata(pin)
    bad_input = name == EXTRACT or bool(changes.keys() & {"model_config", "verified_part"})
    assert classify_error(caught.value, "config") == (3 if bad_input else 2)


@pytest.mark.parametrize("name", [PROFILE, EXTRACT])
@pytest.mark.parametrize(
    "bad",
    [b'{"x":{"a":1,"a":2}}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":1e500}', b'{"a":-Infinity}'],
)
def test_json(tree, name, bad):
    pin = make_inputs(tree)
    (tree / name).write_bytes(bad)
    with pytest.raises(DatasetError, match="Повтор|число") as caught:
        metadata(pin)
    assert classify_error(caught.value, "config") == (2 if name == PROFILE else 3)


@pytest.mark.parametrize("name", [PROFILE, EXTRACT])
def test_syntax_and_pin(tree, name):
    pin = make_inputs(tree)
    update(tree, PROFILE, batch_size=31)
    with pytest.raises(DatasetError, match="H профиля") as caught:
        metadata(pin)
    assert classify_error(caught.value, "config") == 3
    pin = make_inputs(tree)
    (tree / name).write_bytes(b"{")
    with pytest.raises(DatasetError) as caught:
        metadata(pin)
    assert caught.value.__cause__ is not None
    assert classify_error(caught.value, "config") == (2 if name == PROFILE else 3)


@pytest.mark.parametrize(
    "exc,code",
    [
        (PermissionError(), 3),
        (OSError(errno.ENOSPC, "disk"), 4),
        (MemoryError(), 4),
        (KeyboardInterrupt(), 130),
    ],
)
def test_profile_error_priority(tree, monkeypatch, exc, code):
    pin = make_inputs(tree)

    def deny(path):
        assert path == tree / PROFILE
        raise exc

    monkeypatch.setattr(Path, "read_bytes", deny)
    with pytest.raises((DatasetError, MemoryError, KeyboardInterrupt)) as caught:
        metadata(pin)
    cause = caught.value
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert cause is exc
    assert classify_error(caught.value, "config") == classify_error(exc, "config") == code


@pytest.mark.parametrize("ending", [b"", b"\r\n", b"\n\n", b" \n"])
def test_extract_bytes(tree, ending):
    pin = make_inputs(tree)
    path = tree / EXTRACT
    path.write_bytes(path.read_bytes()[:-1] + ending)
    with pytest.raises(DatasetError, match="Байты"):
        metadata(pin)


def test_pin(tree):
    pin = make_inputs(tree)
    altered = update(tree, EXTRACT, images_sha256="0" * 64)
    update(tree, PROFILE, verified_part_sha256=altered)
    with pytest.raises(DatasetError, match="H профиля"):
        metadata(pin)
    file_pin = update(tree, PROFILE, verified_part_sha256=sha((tree / EXTRACT).read_bytes()))
    with pytest.raises(DatasetError, match="H выписки"):
        metadata(file_pin)


@pytest.fixture(autouse=True)
def no_fallback(monkeypatch):
    def forbidden(*args):
        pytest.fail("Обращение к паспорту")

    monkeypatch.setattr(storage, "_manifest", forbidden)


def read(tree, pin):
    checked = storage.verify_train(metadata(pin))
    return storage.iter_images(tree / BASE, "train", verified_part=checked)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("header", "столбцы"),
        ("short", "количество"),
        ("extra", "порядок"),
        ("duplicate", "порядок"),
        ("order", "порядок"),
        ("index", "порядок"),
        ("id", "хешей"),
        ("digest", "хешей"),
        ("split", "порядок"),
        ("width", "порядок"),
        ("height", "порядок"),
        ("dtype", "форма"),
        ("shape", "форма"),
        ("fortran", "форма"),
        ("trailing", "Размер NPY"),
        ("ids_sha256", "128 ID"),
        ("tail_ids_sha256", "127 ID"),
    ],
)
def test_before_first(tree, fault, reason):
    pin = make_inputs(tree, fault)
    with pytest.raises(DatasetError, match=reason):
        next(read(tree, pin))


def test_rgb_before_delivery(tree):
    stream = read(tree, make_inputs(tree, "rgb"))
    assert next(stream).sample_id == "0" * 64
    with pytest.raises(DatasetError, match="RGB train #1"):
        next(stream)


@pytest.mark.parametrize("name", INPUTS)
@pytest.mark.parametrize("fault", ["absent", "damaged", "hardlink", "symlink", "junction"])
def test_inputs(tree, monkeypatch, name, fault):
    pin = make_inputs(tree)
    file = tree / name
    if fault == "absent":
        file.unlink()
    elif fault == "damaged":
        with file.open("r+b") as f:
            f.seek(-1, 2)
            f.write(b"!")
    elif fault == "junction":
        monkeypatch.setattr(Path, "is_junction", lambda self: self == file.parent)
    elif fault == "symlink":
        simulate_stat(monkeypatch, file, stat.ST_MODE, stat.S_IFLNK)
    else:
        try:
            (tree / "alias").hardlink_to(file)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) != 5:
                raise
            print("Имитация жёсткой ссылки", name)
            simulate_stat(monkeypatch, file, stat.ST_NLINK, 2)
    with pytest.raises(DatasetError) as caught:
        next(read(tree, pin))
    expected = 2 if name == PROFILE and fault == "damaged" else 3
    assert classify_error(caught.value, "config") == expected
    if fault == "damaged" and name in (CSV, NPY):
        assert "SHA-256 файла" in str(caught.value)


def test_wrong_context(tree, monkeypatch):
    meta = metadata(make_inputs(tree))
    checked = storage.verify_train(meta)
    for bad in (
        None,
        False,
        {},
        meta,
        replace(checked, ids=()),
        replace(checked, metadata=replace(meta, count=1)),
    ):
        with pytest.raises(DatasetError, match="допуск"):
            next(storage.iter_images(tree / BASE, "train", verified_part=bad))
    for path, part in (
        (tree / BASE, "val"),
        (tree / BASE / ".." / VERSION, "train"),
        (tree / BASE / "other", "train"),
        (tree / "other" / BASE, "train"),
    ):
        with pytest.raises(DatasetError, match="Путь"):
            next(storage.iter_images(path, part, verified_part=checked))
    monkeypatch.setattr(gate, "_ROOT", tree / "other")
    with pytest.raises(DatasetError, match="корня"):
        next(storage.iter_images(tree / BASE, "train", verified_part=checked))


def test_early_stop(tree, monkeypatch):
    hashes = []
    rgb = []
    file_hash = storage.file_hash
    rgb_hash = storage.rgb_hash

    def track(file):
        hashes.append(file)
        return file_hash(file)

    def pixel(image):
        rgb.append(image.shape)
        return rgb_hash(image)

    monkeypatch.setattr(storage, "file_hash", track)
    monkeypatch.setattr(storage, "rgb_hash", pixel)
    checked = storage.verify_train(metadata(make_inputs(tree)))
    assert hashes == [tree / CSV, tree / NPY] and not rgb
    for n in (1, 127, 128):
        stream = storage.iter_images(tree / BASE, "train", verified_part=checked)
        samples = list(islice(stream, n)) if n < 128 else list(stream)
        assert len(samples) == len(rgb) == n
        assert tuple(s.sample_id for s in samples) == checked.ids[:n]
        assert all(isinstance(s.image, np.memmap) and s.image.mode == "r" for s in samples)
        rgb.clear()
    assert hashes == [tree / CSV, tree / NPY]


@pytest.mark.parametrize("fault", ["crlf", "quoted", "version", "truncated"])
def test_inner_format(tree, fault):
    make_inputs(tree)
    name = CSV if fault in ("crlf", "quoted") else NPY
    raw = (tree / name).read_bytes()
    if fault == "crlf":
        raw = raw.replace(b"\n", b"\r\n")
    elif fault == "quoted":
        raw = raw.replace(b"row_index", b'"row_index"')
    elif fault == "version":
        raw = raw[:6] + b"\x02" + raw[7:]
    else:
        raw = raw[:-1]
    (tree / name).write_bytes(raw)
    digest = update(tree, EXTRACT, **{"split_sha256" if name == CSV else "images_sha256": sha(raw)})
    pin = update(tree, PROFILE, verified_part_sha256=digest)
    with pytest.raises(DatasetError, match="Формат CSV" if name == CSV else "train.npy"):
        next(read(tree, pin))


def test_profile_snapshot(tree, monkeypatch):
    pin = make_inputs(tree)
    original = Path.read_bytes
    calls = []

    def snapshot(file):
        calls.append(file)
        return original(file)

    monkeypatch.setattr(Path, "read_bytes", snapshot)
    meta = metadata(pin)
    assert calls == [tree / PROFILE, tree / EXTRACT]
    assert meta.profile_sha256 == pin
    assert meta.selection == "first-by-id" and (meta.size, meta.tail_size) == (128, 127)
