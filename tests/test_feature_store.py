"""U6–U8 и U14 на искусственных входах без модели и поставок данных."""

import csv
import hashlib
import json
from dataclasses import replace
from uuid import uuid4

import numpy as np
import pytest

from clip_lab.clip_encoder import EmbeddingBatch
from clip_lab.datasets.base import canonical, fingerprint
from clip_lab.feature_store import (
    CorruptVersion,
    CreatorReport,
    Expected,
    FeaturePlan,
    IncompatibleVersion,
    Producer,
    StoreError,
    UnconfirmedOrigin,
    open_verified,
    publish,
    storage,
)

TEXTS = (("control-01", "a circle, red and white"), (" 001 ", ' "NaN", Б '), ("NA", "007"))
IMAGES = tuple((fingerprint(i), fingerprint(["rgb", i])) for i in range(3))


def inputs(root, modality="texts", scope="science"):
    images = modality == "images"
    if images:
        source = dict(
            dataset_id="fixture",
            prepared_version="a" * 64,
            split="train",
            selection="full" if scope == "science" else "first-3-by-id",
            split_sha256="b" * 64,
            images_sha256="c" * 64,
        )
        files = ["preprocessor_config.json"]
        libs = {"torchvision": "1", "pillow": "1"}
        settings = dict(
            format="uint8-hwc",
            rgb=True,
            interpolation="bicubic",
            resize=224,
            center_crop=224,
            scale=1 / 255,
            mean=[0.1] * 3,
            std=[0.2] * 3,
        )
    else:
        source = dict(list_id="control", list_version="1")
        files = ["tokenizer.json", "special_tokens_map.json", "tokenizer_config.json"]
        libs = {"tokenizers": "1"}
        settings = dict(
            tokenization="BPE",
            vocab_size=49408,
            lowercase=True,
            bos_id=49406,
            eos_id=49407,
            pad_id=49407,
            attention_mask=True,
            padding_side="right",
            padding="longest",
            limit=77,
            truncation=False,
        )
    recipe = dict(
        model=dict(
            model_id="fixture",
            revision="1",
            config_sha256="0" * 64,
            weights_sha256="1" * 64,
            projection_dim=512,
        ),
        preprocessing=dict(
            revision="1",
            files=dict.fromkeys(files, "2" * 64),
            backend="fixture",
            settings=settings,
            libraries=libs,
        ),
        compute=dict(
            encoder_version="clip-v1",
            projection="projected-pooler",
            software_backend="torch",
            attention_policy="auto",
            normalization="vector-norm-fp32-v1",
            precision="fp32",
            tf32=False,
            autocast=False,
            libraries=dict.fromkeys(["numpy", "torch", "transformers", "safetensors"], "1"),
        ),
    )
    return dict(
        root=root,
        modality=modality,
        scope=scope,
        source=source,
        recipe=recipe,
        records=list(IMAGES if images else TEXTS),
        split_rows=3 if images and scope == "science" else None,
    )


def artifacts(plan):
    return {"embeddings.npy": "3" * 64, plan.csv_name: "4" * 64}


def test_identity_and_control_row(tmp_path):
    args = inputs(tmp_path)
    plan = FeaturePlan(**args)
    assert (
        fingerprint(TEXTS[0][1])
        == "3c83f217923704cefd4fe54f7ddbd95782c0b27c2227b91958dcb835e4565cf3"
    )
    vector = np.eye(1, 512, dtype="<f4").tobytes()
    assert (
        plan.row_sha256(0, vector)
        == "d561bd8120431a327ca4936e09d38e3a6ba7012d7c0c3f5580201f054a0ca640"
    )
    recipe = args["recipe"]
    m, p = fingerprint(recipe["model"]), fingerprint(recipe["preprocessing"])
    i = fingerprint(["texts", args["source"], TEXTS])
    k = fingerprint(
        ["recipe-v1", "science", "texts", m, p, i, recipe["compute"], 3, 512, "<f4", "C"]
    )
    a = artifacts(plan)
    c = fingerprint(["content-v1", a])
    doc = plan.manifest(a)
    assert doc["ids_sha256"] == fingerprint([x[0] for x in TEXTS])
    assert doc["compatibility_key"] == plan.compatibility_key == k
    assert doc["content_fingerprint"] == c
    assert doc["feature_version"] == fingerprint(["feature-v1", k, c])
    a["embeddings.npy"] = "5" * 64
    other = plan.manifest(a)
    assert other["compatibility_key"] == k
    for name in ("feature_version", "content_fingerprint"):
        assert doc[name] != other[name]


@pytest.mark.parametrize("modality", ["images", "texts"])
def test_snapshot_and_order(tmp_path, modality):
    args = inputs(tmp_path, modality)
    args["records"] = [list(pair) for pair in args["records"]]
    plan = FeaturePlan(**args)
    doc = plan.manifest(artifacts(plan))
    for pos in (0, 1):
        args["records"][0][pos] = "6" * 64
        assert FeaturePlan(**args).compatibility_key != plan.compatibility_key
        args["records"][0][pos] = plan.records[0][pos]
    args["records"].reverse()
    assert FeaturePlan(**args).compatibility_key != plan.compatibility_key
    args["records"].reverse()
    args["source"]["prepared_version" if modality == "images" else "list_version"] = "7" * 64
    assert FeaturePlan(**args).compatibility_key != plan.compatibility_key
    args["records"].clear()
    args["recipe"]["preprocessing"]["settings"].clear()
    assert plan.manifest(artifacts(plan)) == doc
    assert plan.records == (IMAGES if modality == "images" else TEXTS)


@pytest.mark.parametrize(
    ("section", "name"),
    [
        ("model", "revision"),
        ("model", "weights_sha256"),
        ("preprocessing", "revision"),
        ("compute", "attention_policy"),
        ("compute", "software_backend"),
        ("compute", "encoder_version"),
    ],
)
def test_same_content_different_profile(tmp_path, section, name):
    args = inputs(tmp_path)
    plan = FeaturePlan(**args)
    args["recipe"][section][name] = "a" * 64 if name.endswith("sha256") else "explicit"
    other = FeaturePlan(**args)
    a, b = (x.manifest(artifacts(plan)) for x in (plan, other))
    assert a["compatibility_key"] != b["compatibility_key"]
    assert a["content_fingerprint"] == b["content_fingerprint"]
    assert a["feature_version"] != b["feature_version"]


def test_separate_preprocessing(tmp_path):
    image, text = inputs(tmp_path, "images"), inputs(tmp_path)
    visual = FeaturePlan(**image)
    initial = FeaturePlan(**text)
    text["recipe"]["preprocessing"]["settings"]["limit"] = 76
    assert initial.compatibility_key != FeaturePlan(**text).compatibility_key
    assert visual.compatibility_key == FeaturePlan(**image).compatibility_key
    image["recipe"]["preprocessing"]["settings"]["mean"][0] = 0.5
    assert visual.compatibility_key != FeaturePlan(**image).compatibility_key
    image["recipe"]["preprocessing"]["files"]["tokenizer.json"] = "0" * 64
    with pytest.raises(ValueError):
        FeaturePlan(**image)


def test_config_endings_and_unknown_kernel(tmp_path):
    args = inputs(tmp_path)
    before = FeaturePlan(**args)
    raw = canonical(args["recipe"]) + b"\n"
    crlf = raw.replace(b"\n", b"\r\n")
    assert hashlib.sha256(raw).digest() != hashlib.sha256(crlf).digest()
    for data in (raw, crlf):
        args["recipe"] = json.loads(data)
        assert FeaturePlan(**args).compatibility_key == before.compatibility_key
    # Ядро неизвестно. Наблюдение с причиной остаётся во внешнем отчёте.
    compute = args["recipe"]["compute"]
    assert compute["attention_policy"] == "auto"
    for field in ("observed_kernel", "device", "batch_size", "run_id"):
        compute[field] = None
        with pytest.raises(ValueError):
            FeaturePlan(**args)
        del compute[field]
    for field in ("software_backend", "attention_policy", "tf32", "autocast", "precision"):
        with pytest.raises(ValueError):
            FeaturePlan(**(args | {"recipe": args["recipe"] | {"compute": compute | {field: 0}}}))


def test_invalid_plan(tmp_path):
    args = inputs(tmp_path, "images")
    for patch in (
        {"split_rows": True},
        {"split_rows": 2},
        {"records": []},
        {"records": [IMAGES[0]] * 3},
        {"source": args["source"] | {"selection": "subset"}},
        {"records": TEXTS},
        {"scope": "../pilot"},
    ):
        with pytest.raises(ValueError):
            FeaturePlan(**(args | patch))


def author(build=0):
    return Producer(str(uuid4()), build, "2026-12-19T10:00:00Z", "a" * 40)


def batches(plan, offset=0):
    vectors = np.eye(3, 512, k=offset, dtype="<f4")
    yield EmbeddingBatch(plan.ids[:2], vectors[:2])
    yield EmbeddingBatch(plan.ids[2:], vectors[2:])


def evidence(plan, ref):
    return Expected(plan, CreatorReport(ref.run_id, "completed", ref, "created"))


def location(plan, ref):
    area = plan.root / ref.scope
    if ref.scope == "pilot":
        area = area / ref.run_id / str(ref.build)
    return area / ref.modality / ref.feature_version


def save(plan, offset=0):
    return publish(plan, batches(plan, offset), author())


@pytest.fixture(params=["images", "texts"])
def plan(tmp_path, request):
    return FeaturePlan(**inputs(tmp_path, request.param))


def test_round_trip(plan):
    ref = save(plan)
    directory = location(plan, ref)
    assert {p.name for p in directory.iterdir()} == {
        "run.json",
        "manifest.json",
        plan.csv_name,
        "embeddings.npy",
    }
    raw = (directory / plan.csv_name).read_bytes()
    assert b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf") and raw.endswith(b"\n")
    rows = list(csv.reader(raw.decode().splitlines()))[1:]
    assert [(r[1], r[2]) for r in rows] == list(plan.records)
    assert [r[0] for r in rows] == ["0", "1", "2"]
    if plan.modality == "texts":
        assert b'0,control-01,"a circle, red and white",d561bd81' in raw
        assert b'1, 001 ," ""NaN"", ' in raw
    else:
        prefix = canonical(["row-v1", "images", 0, *IMAGES[0], "<f4", 512])
        assert (
            rows[0][3] == hashlib.sha256(prefix + np.eye(1, 512, dtype="<f4").tobytes()).hexdigest()
        )
    a = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (plan.csv_name, "embeddings.npy")
    }
    assert ref.content_fingerprint == fingerprint(["content-v1", a])
    assert ref.feature_version == fingerprint(
        ["feature-v1", plan.compatibility_key, ref.content_fingerprint]
    )
    assert (directory / "embeddings.npy").read_bytes()[:8] == b"\x93NUMPY\x01\x00"
    for _ in range(2):
        with open_verified(ref, evidence(plan, ref)) as view:
            assert view.ids == plan.ids
            assert isinstance(view.vectors, np.memmap)
            assert view.vectors.mode == "r" and not view.vectors.flags.writeable
            np.testing.assert_array_equal(view.vectors, np.eye(3, 512))
            with pytest.raises(ValueError):
                view.vectors[0, 0] = 0
            mapping = view.vectors
        assert mapping._mmap.closed
        with pytest.raises(StoreError, match="закрыто"):
            _ = view.vectors
        view.close()


@pytest.mark.parametrize(
    "defect",
    [
        "short",
        "extra",
        "duplicate",
        "reverse",
        "empty",
        "columns",
        "dtype",
        "nan",
        "inf",
        "zero",
        "norm",
        "fortran",
        "rows",
    ],
)
def test_invalid_stream(plan, defect):
    first, last = batches(plan)
    x = first.vectors
    stream = [first, last]
    if defect == "short":
        stream.pop()
    elif defect == "extra":
        stream.append(first)
    elif defect == "duplicate":
        stream[1] = replace(last, ids=(first.ids[-1],))
    elif defect == "reverse":
        stream[0] = replace(first, ids=first.ids[::-1])
    elif defect == "empty":
        stream.append(EmbeddingBatch((), x[:0]))
    elif defect in ("columns", "rows", "dtype", "fortran"):
        stream[0] = replace(
            first,
            vectors={
                "columns": x[:, :511].copy(),
                "rows": x[:1],
                "dtype": x.astype("float64"),
                "fortran": np.asfortranarray(x),
            }[defect],
        )
    else:
        x[0, 0] = {"nan": np.nan, "inf": np.inf, "zero": 0, "norm": 1.00002}[defect]
    with pytest.raises(IncompatibleVersion):
        publish(plan, stream, author())


@pytest.mark.parametrize(
    "defect",
    [
        "csv",
        "npy",
        "both",
        "vector",
        "tail",
        "short",
        "object",
        "bom",
        "crlf",
        "index",
        "csv_tail",
        "header",
        "extra",
        "missing",
        "dtype",
        "fortran",
        "nan",
        "norm",
    ],
)
def test_corrupt_files(plan, defect):
    ref = save(plan)
    directory = location(plan, ref)
    table = directory / plan.csv_name
    path = directory / "embeddings.npy"
    data = table.read_bytes()
    lines = data.splitlines(keepends=True)
    if defect in ("csv", "both"):
        table.write_bytes(lines[0] + lines[2] + lines[1] + lines[3])
    if defect in ("npy", "both", "vector", "dtype", "fortran", "nan", "norm"):
        x = np.load(path, allow_pickle=False)
        if defect in ("npy", "both"):
            x[[0, 1]] = x[[1, 0]]
        elif defect == "dtype":
            x = x.astype("float64")
        elif defect == "fortran":
            x = np.asfortranarray(x)
        else:
            x[2, 2] = {"vector": -1, "nan": np.nan, "norm": 0}[defect]
        np.save(path, x, allow_pickle=False)
    elif defect == "tail":
        path.write_bytes(path.read_bytes() + b"\0")
    elif defect == "short":
        path.write_bytes(path.read_bytes()[:-1])
    elif defect == "object":
        np.save(path, np.array([None], dtype=object))
    elif defect == "extra":
        (directory / "extra").touch()
    elif defect == "missing":
        table.unlink()
    elif defect == "header":
        path.write_bytes(b"\x93NUMPY\x01\x00\xff\xff" + path.read_bytes()[10:])
    elif defect != "csv":
        table.write_bytes(
            {
                "bom": b"\xef\xbb\xbf" + data,
                "crlf": data.replace(b"\n", b"\r\n"),
                "index": data.replace(b"\n0,", b"\n00,"),
                "csv_tail": data + lines[0],
            }[defect]
        )
    with pytest.raises(CorruptVersion):
        open_verified(ref, evidence(plan, ref))


@pytest.mark.parametrize("file", ["manifest.json", "run.json"])
@pytest.mark.parametrize("change", ["bool", "duplicate", "extra", "missing", "path", "crlf"])
def test_closed_json_schema(plan, file, change):
    ref = save(plan)
    path = location(plan, ref) / file
    raw = path.read_bytes()
    doc = json.loads(raw)
    if change == "duplicate":
        raw = b'{"schema_version":1,' + raw[1:]
    elif change == "crlf":
        raw = raw[:-1] + b"\r\n"
    else:
        if change == "bool":
            doc["schema_version"] = True
        elif change == "missing":
            del doc["schema_version"]
        elif change == "path" and file == "manifest.json":
            doc["artifacts"]["../x"] = doc["artifacts"].pop("embeddings.npy")
        elif change == "path":
            doc["run_id"] = "../x"
        else:
            doc["extra"] = 1
        raw = canonical(doc) + b"\n"
    path.write_bytes(raw)
    # Даже с новым внешним хешем запрещено менять схему.
    ref = replace(ref, **{file.split(".")[0] + "_sha256": hashlib.sha256(raw).hexdigest()})
    with pytest.raises(CorruptVersion):
        open_verified(ref, evidence(plan, ref))


def test_receipt_and_profile(plan):
    ref = save(plan)
    args = inputs(plan.root, plan.modality)
    args["recipe"]["compute"]["attention_policy"] = "eager"
    with pytest.raises(IncompatibleVersion):
        open_verified(ref, evidence(FeaturePlan(**args), ref))
    path = location(plan, ref) / "run.json"
    path.write_bytes(path.read_bytes().replace(b"10:00", b"11:00"))
    with pytest.raises(UnconfirmedOrigin, match="run.json"):
        open_verified(ref, evidence(plan, ref))


def test_same_key_cannot_replace_pinned_version(plan):
    first = save(plan)
    second = save(plan, 1)
    assert first.compatibility_key == second.compatibility_key
    assert first.content_fingerprint != second.content_fingerprint
    assert first.feature_version != second.feature_version
    pinned = FeaturePlan(**inputs(plan.root, plan.modality), pinned_version=first.feature_version)
    with pytest.raises(IncompatibleVersion, match="другая V"):
        open_verified(second, evidence(pinned, second))
    with pytest.raises(IncompatibleVersion, match="другая V"):
        save(pinned, 1)
    with open_verified(first, evidence(pinned, first)):
        pass
    expected = evidence(plan, first)
    with pytest.raises(UnconfirmedOrigin):
        open_verified(second, expected)
    with pytest.raises(IncompatibleVersion):
        open_verified(None, expected)
    # Полностью самосогласованная другая версия по закреплённому адресу.
    for path in location(plan, second).iterdir():
        (location(plan, first) / path.name).write_bytes(path.read_bytes())
    with pytest.raises(CorruptVersion, match="K, C, V"):
        open_verified(first, expected)


@pytest.mark.parametrize(
    "status", ["running", "failed", "interrupted", "missing", "wrong", "reused"]
)
def test_author_required(plan, status):
    ref = save(plan)
    report = evidence(plan, ref).report
    if status == "missing":
        report = None
    elif status == "wrong":
        report = replace(report, run_id=str(uuid4()))
    elif status == "reused":
        report = replace(report, role="reused")
    else:
        report = replace(report, status=status)
    with pytest.raises(UnconfirmedOrigin):
        open_verified(ref, Expected(plan, report))
    with pytest.raises(UnconfirmedOrigin) as failure:
        publish(plan, batches(plan), replace(author(), lookup=lambda v: report))
    assert (failure.value.staging / "pending" / "run.json").is_file()
    with open_verified(ref, evidence(plan, ref)):
        pass


@pytest.mark.parametrize(
    "field",
    [
        "run_id",
        "build",
        "manifest_sha256",
        "run_sha256",
        "compatibility_key",
        "content_fingerprint",
        "feature_version",
    ],
)
def test_wrong_external_evidence(plan, field):
    ref = save(plan)
    bad = replace(ref, **{field: {"run_id": str(uuid4()), "build": 1}.get(field, "0" * 64)})
    with pytest.raises(UnconfirmedOrigin):
        open_verified(ref, evidence(plan, bad))
    with pytest.raises(StoreError):
        open_verified(bad, evidence(plan, bad))


def test_two_writers(plan):
    # Первый ещё пишет. Второй публикует и получает подтверждение до rename первого.
    reports = {}
    original = {}

    def interleaved():
        first, last = batches(plan)
        yield first
        winner = save(plan)
        reports[winner.feature_version] = evidence(plan, winner).report
        original.update({p.name: p.read_bytes() for p in location(plan, winner).iterdir()})
        yield last

    producer = replace(author(), lookup=reports.get)
    ref = publish(plan, interleaved(), producer)
    assert ref.run_id != producer.run_id
    assert ref == reports[ref.feature_version].ref
    assert original == {p.name: p.read_bytes() for p in location(plan, ref).iterdir()}
    assert not list((plan.root / "staging").iterdir())


def test_no_overwrite_even_empty(plan, monkeypatch):
    rename = storage._rename

    def occupied(source, target):
        target.mkdir()
        rename(source, target)

    monkeypatch.setattr(storage, "_rename", occupied)
    with pytest.raises(UnconfirmedOrigin) as failure:
        save(plan)
    assert not list(failure.value.destination.iterdir())
    assert len(list((failure.value.staging / "pending").iterdir())) == 4


def test_corrupt_winner_untouched(plan):
    ref = save(plan)
    path = location(plan, ref) / "embeddings.npy"
    path.write_bytes(b"bad")
    with pytest.raises(CorruptVersion):
        publish(plan, batches(plan), replace(author(), lookup=lambda v: evidence(plan, ref).report))
    assert path.read_bytes() == b"bad"


@pytest.mark.parametrize("phase", ["stream", "verify", "rename", "after"])
def test_failure_retry(plan, phase, monkeypatch):
    producer = author()

    def stream():
        yield from batches(plan)
        if phase == "stream":
            raise RuntimeError("сбой потока")

    write = storage._write_candidate

    def broken(path, *args):
        ref = write(path, *args)
        (path / "manifest.json").write_bytes(b"{}")
        return ref

    rename = storage._rename

    def fault(source, target):
        if phase == "after":
            rename(source, target)
        raise PermissionError("том недоступен")

    with monkeypatch.context() as patch:
        if phase == "verify":
            patch.setattr(storage, "_write_candidate", broken)
        if phase in ("rename", "after"):
            patch.setattr(storage, "_rename", fault)
        with pytest.raises(StoreError) as failure:
            publish(plan, stream(), producer)
    error = failure.value
    pending = error.staging / "pending"
    assert error.staging.is_dir()
    if phase == "after":
        assert not pending.exists()
        assert len(list(error.destination.iterdir())) == 4
        with pytest.raises(UnconfirmedOrigin):
            save(plan)
        assert (
            json.loads((error.destination / "run.json").read_bytes())["run_id"] == producer.run_id
        )
    else:
        assert pending.is_dir()
        assert not list(plan.root.glob("science/*/*"))
        retry = save(plan)
        assert retry.run_id != producer.run_id and pending.is_dir()
        with open_verified(retry, evidence(plan, retry)):
            pass
    if phase == "verify":
        assert isinstance(error, CorruptVersion)
    else:
        assert isinstance(error.__cause__, (RuntimeError, PermissionError))


def test_pilot_fresh_build(plan):
    pilot = FeaturePlan(**inputs(plan.root, plan.modality, "pilot"))
    producer = author(build=1)
    first = publish(pilot, batches(pilot), producer)
    other = publish(pilot, batches(pilot), replace(producer, build=2))
    assert first.feature_version == other.feature_version
    assert location(pilot, first) != location(pilot, other)
    assert location(pilot, first).is_dir() and location(pilot, other).is_dir()
    with pytest.raises(IncompatibleVersion):
        publish(pilot, iter(()), replace(producer, lookup=lambda v: evidence(pilot, first).report))
    with pytest.raises(IncompatibleVersion):
        open_verified(first, evidence(plan, first))
    with open_verified(first, evidence(pilot, first)):
        pass
    science = save(plan)
    assert science.compatibility_key != first.compatibility_key
    with pytest.raises(IncompatibleVersion):
        open_verified(science, evidence(pilot, science))


@pytest.mark.parametrize(
    "change",
    [
        {"build": False},
        {"build": -1},
        {"run_id": "../root"},
        {"created_utc": "2026-01-01"},
        {"code_revision": "abcd"},
    ],
)
def test_bad_producer(change):
    with pytest.raises(ValueError):
        replace(author(), **change)


def test_paths(plan, monkeypatch):
    args = inputs(plan.root / "..")
    with pytest.raises(ValueError):
        FeaturePlan(**args)
    ref = save(plan)
    directory = location(plan, ref)
    for field in ("run_id", "feature_version", "modality", "scope"):
        with pytest.raises(ValueError):
            replace(ref, **{field: "../escape"})
    path_type = type(directory)
    with monkeypatch.context() as patch:
        patch.setattr(path_type, "is_junction", lambda p: p == directory.parent)
        with pytest.raises(CorruptVersion):
            open_verified(ref, evidence(plan, ref))
        with pytest.raises(CorruptVersion):
            save(plan, 1)
    with monkeypatch.context() as patch:
        patch.setattr(path_type, "is_symlink", lambda p: p == directory / "embeddings.npy")
        with pytest.raises(CorruptVersion):
            open_verified(ref, evidence(plan, ref))
    original = path_type.lstat

    def different_volume(p):
        info = original(p)
        if p == directory.parent:
            from types import SimpleNamespace

            return SimpleNamespace(st_mode=info.st_mode, st_dev=info.st_dev + 1)
        return info

    monkeypatch.setattr(path_type, "lstat", different_volume)
    with pytest.raises(CorruptVersion, match="томами"):
        save(plan, 1)


def test_recipe_change_same_bytes(plan):
    ref = save(plan)
    args = inputs(plan.root, plan.modality)
    args["recipe"]["compute"]["attention_policy"] = "eager"
    changed = FeaturePlan(**args)
    other = publish(changed, [EmbeddingBatch(plan.ids, np.eye(3, 512, dtype="<f4"))], author())
    assert ref.run_id != other.run_id
    assert ref.compatibility_key != other.compatibility_key
    assert ref.content_fingerprint == other.content_fingerprint
    assert ref.feature_version != other.feature_version


def test_reopen_without_encoder(plan, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Повторное кодирование или публикация")

    ref = save(plan)
    monkeypatch.setattr(storage, "_write_candidate", forbidden)
    monkeypatch.setattr("clip_lab.clip_encoder.open_encoder", forbidden)
    with open_verified(ref, evidence(plan, ref)) as view:
        assert view.ids == plan.ids
        if plan.modality == "texts":
            assert (ref.compatibility_key, ref.content_fingerprint, ref.feature_version) == (
                "383cd7483b64c62c495cda5d808e31ec9883098e2b4d54988ff56bd5be76f4b5",
                "eccdde02f6c3cad49ef0c21785ec35451b7289e04e3a1c80bee779d9bb010b29",
                "c0d9d8ad95f0b836bada84b4b448b3789ae6c180d84dbcaa9addaa03ea272bf2",
            )


def test_one_shot_stream_and_snapshot(tmp_path):
    args = inputs(tmp_path)
    plan = FeaturePlan(**args)

    def stream():
        args["records"].clear()
        args["recipe"]["compute"]["libraries"].clear()
        buffer = np.zeros((1, 512), dtype="<f4")
        for i, key in enumerate(plan.ids):
            buffer.fill(0)
            buffer[0, i] = 1
            yield EmbeddingBatch((key,), buffer)

    ref = publish(plan, stream(), author())
    independent = FeaturePlan(**inputs(tmp_path))
    with open_verified(ref, evidence(independent, ref)) as view:
        np.testing.assert_array_equal(view.vectors, np.eye(3, 512))


def test_exclusive_files(plan):
    def stream():
        pending = next((plan.root / "staging").glob("*/pending"))
        (pending / "run.json").write_bytes(b"occupied")
        yield from batches(plan)

    with pytest.raises(CorruptVersion) as error:
        publish(plan, stream(), author())
    assert (error.value.staging / "pending" / "run.json").read_bytes() == b"occupied"


def test_consistent_reordering_does_not_change_expectations(plan):
    ref = save(plan)
    args = inputs(plan.root, plan.modality)
    args["records"].reverse()
    other = FeaturePlan(**args)
    vectors = np.eye(3, 512, dtype="<f4")[::-1].copy()
    alternate = publish(other, [EmbeddingBatch(other.ids, vectors)], author())
    with pytest.raises(IncompatibleVersion):
        open_verified(alternate, evidence(plan, alternate))
    for path in location(other, alternate).iterdir():
        (location(plan, ref) / path.name).write_bytes(path.read_bytes())
    with pytest.raises(CorruptVersion, match="Строка 0"):
        open_verified(ref, evidence(plan, ref))


def test_hard_link_count(plan, monkeypatch):
    from types import SimpleNamespace

    ref = save(plan)
    receipt = location(plan, ref) / "run.json"
    original = type(receipt).lstat

    def linked(p):
        info = original(p)
        if p == receipt:
            return SimpleNamespace(st_mode=info.st_mode, st_nlink=2, st_dev=info.st_dev)
        return info

    monkeypatch.setattr(type(receipt), "lstat", linked)
    with pytest.raises(CorruptVersion, match="ссылка"):
        open_verified(ref, evidence(plan, ref))
