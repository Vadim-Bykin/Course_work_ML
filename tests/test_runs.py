"""U8, части U9/U12/U13. Файлы реальные, показания и входы искусственные."""

import errno
import json
from dataclasses import replace
from uuid import UUID, uuid4

import numpy as np
import pytest
import torch
from test_feature_store import inputs, location

from clip_lab.artifacts import runs
from clip_lab.artifacts.runs import (
    ReportError,
    RunPlan,
    begin_run,
    checkpoint,
    classify_error,
    finish_run,
    read_completed,
    record_repeat,
)
from clip_lab.clip_encoder import EmbeddingBatch
from clip_lab.clip_encoder.validation import compare_scores
from clip_lab.datasets.base import canonical, fingerprint
from clip_lab.feature_store import (
    Expected,
    FeaturePlan,
    StoreError,
    UnconfirmedOrigin,
    open_verified,
    publish,
    storage,
)

CONTROLS = (
    "a red circle on a white background",
    "a blue square",
    "a green triangle on a black background",
)
OPS = {"image_batch": 10, "texts": 10, "gallery_build": 3}


def setup(root, pilot=True, reuse=()):
    scope = "pilot" if pilot else "science"
    image = inputs(root / "features", "images", scope)
    text = inputs(root / "features", "texts", scope)
    text["records"] = list(zip(("red", "blue", "green"), CONTROLS, strict=True))
    if pilot:
        image["records"] = sorted((fingerprint(i), fingerprint([i])) for i in range(128))
        image["source"].update(dataset_id="bloodmnist_224", selection="first-by-id")
    for ref in reuse:
        (image if ref.modality == "images" else text)["pinned_version"] = ref.feature_version
    images, texts = FeaturePlan(**image), FeaturePlan(**text)
    config = dict(
        schema_version=1,
        series="E0" if pilot else "technical",
        protocol="pilot-v1" if pilot else "technical-v1",
        model_config="configs/model.json",
        compute_request=dict(
            software_backend="torch",
            attention_policy="auto",
            precision="fp32",
            tf32=False,
            autocast=False,
        ),
        dataset_id=image["source"]["dataset_id"],
        split="train",
        selection=image["source"]["selection"],
        count=len(images.ids),
        ids_sha256=fingerprint(images.ids),
        controls="e1.2-v1",
        seed=None,
        device="cuda",
        batch_size=32,
        operations=list(OPS) if pilot else [],
    )
    if pilot:
        config.update(
            verified_part="data/pilot-inputs/bloodmnist-train.json",
            verified_part_sha256="b" * 64,
            tail_count=127,
            tail_ids_sha256=fingerprint(images.ids[:-1]),
            compare_cpu=True,
            ram=dict(method="windows_working_set", interval_ms=10),
        )
    env = dict(
        python="3.12",
        libraries=dict.fromkeys(
            "torch torchvision transformers pillow tokenizers numpy safetensors".split(), "1"
        ),
        locks={"requirements.lock": "b" * 64},
        os="Windows",
        cpu="fixture",
        ram=1000,
        gpu="fixture",
        vram=1000,
        driver="1",
        runtime="1",
        requested="cuda",
        device="cuda",
        observed_kernel=None,
        kernel_reason="unavailable",
        precision="fp32",
        tf32=False,
        autocast=False,
        power="ac",
        load="low",
        cache="warm",
        threads=1,
    )
    return dict(
        images=images,
        texts=texts,
        config=config,
        overrides={},
        reuse=reuse,
        code=dict(revision="a" * 40, dirty=False, diff_sha256=None),
        environment=env,
        comparisons=dict(
            control=dict(
                images=["i"], texts=["a", "b"], atol=1e-4, rtol=0, limits=dict(components=1e-5)
            )
        ),
    )


def checks(plan, delta=0.0):
    before, after = ("single", "cuda", 1), ("batch", "cuda", 32)
    a = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    b = torch.tensor([[0.0, delta]], dtype=torch.float64)
    comparison = compare_scores(a, b, ("i",), ("a", "b"), before, after, atol=1e-4)
    comparison.update(
        scores=[a.tolist(), b.tolist()],
        before=before,
        after=after,
        deltas=dict(components=dict(max=1e-5, at=[0, 0], numeric_ok=True)),
    )
    ids = plan.images.ids
    batches = dict(ids=[ids[i : i + 32] for i in range(0, len(ids), 32)])
    if plan.pilot:
        batches["tail_ids"] = [ids[:-1][i : i + 32] for i in range(0, 127, 32)]
    return dict(
        parameters_before="f" * 64,
        parameters_after="f" * 64,
        comparisons=dict(control=comparison),
        batches=batches,
        access=["verified_part", "splits/train.csv", "images/train.npy"] if plan.pilot else [],
    )


def repeat(op="image_batch", n=1):
    build = op == "gallery_build"
    units = {"image_batch": 32, "texts": 3, "gallery_build": 128}[op]
    return dict(
        operation=op,
        number=n,
        phase="measurement",
        device="cuda",
        units=units,
        batch_size=32,
        cache="fresh" if build else "ram",
        duration_ns=100,
        speed=units * 10**7,
        status="completed",
        ram_baseline=20,
        ram_final=30,
        ram_max_observed=30,
        ram_delta=10,
        ram_samples=[
            dict(offset_ns=-1, bytes=20, kind="baseline"),
            dict(offset_ns=101, bytes=30, kind="final"),
        ],
        ram_intervals_ns=[102],
        ram_internal_count=0,
        ram_largest_gap_ns=102,
        ram_boundaries_only=True,
        ram_errors=[],
        allocated=10,
        reserved=15,
        peak_allocated=20,
        peak_reserved=30,
        build=n if build else None,
        encoded_rows=128 if build else None,
    )


@pytest.fixture
def plan(tmp_path):
    return RunPlan(**setup(tmp_path))


def test_lifecycle_and_retry(plan, monkeypatch):
    first = begin_run(plan)
    assert UUID(first.run_id).version == 4
    assert first.path.read_bytes() == canonical(first.report) + b"\n"
    assert first.report["phase"] == "preflight" and first.report["finished_utc"] is None
    with monkeypatch.context() as patch:
        patch.setattr(runs, "uuid4", lambda: UUID(first.run_id))
        with pytest.raises(FileExistsError):
            begin_run(plan)
    with pytest.raises(ReportError):
        read_completed(plan, first.run_id)
    active = checkpoint(first, "model")
    with pytest.raises(ReportError):
        finish_run(first, failure=MemoryError())
    end = finish_run(active, failure=RuntimeError("SECRET C:/local"))
    assert end.report["status"] == "failed" and end.report["error"]["code"] == 4
    assert b"SECRET" not in first.path.read_bytes()
    with pytest.raises(ReportError):
        finish_run(active, failure=KeyboardInterrupt())
    with pytest.raises(ReportError):
        checkpoint(end, "model")
    retry = begin_run(plan, retry_of=end.run_id)
    assert retry.run_id != end.run_id and retry.report["retry_of"] == end.run_id
    assert not retry.report["repeats"]
    for raw in (end.path.read_bytes(), b"{", b'{"status":"completed","status":"completed"}'):
        end.path.write_bytes(raw)
        with pytest.raises(ReportError):
            read_completed(plan, end.run_id)
    end.path.unlink()
    with pytest.raises(ReportError):
        read_completed(plan, end.run_id)


def test_replace_failure(plan, monkeypatch):
    run = begin_run(plan)
    raw = run.path.read_bytes()

    def fail(source, target):
        raise PermissionError()

    monkeypatch.setattr(runs.os, "replace", fail)
    with pytest.raises(PermissionError):
        checkpoint(run, "model")
    with pytest.raises(KeyboardInterrupt) as error:
        finish_run(run, failure=KeyboardInterrupt())
    assert error.value.__notes__ and run.path.read_bytes() == raw


def test_snapshots(tmp_path):
    args = setup(tmp_path)
    plan = RunPlan(**args)
    args["environment"]["libraries"].clear()
    args["config"]["operations"].clear()
    info = checks(plan)
    run = checkpoint(begin_run(plan), "checks", checks=info)
    info.clear()
    active = checkpoint(run, "measure")
    data = repeat()
    one = record_repeat(active, data)
    data["ram_samples"].clear()
    one.report["checks"].clear()
    assert one.report["checks"] and one.report["repeats"][0]["ram_samples"]
    assert one.report["environment"]["libraries"] and one.report["config"]["operations"]
    with pytest.raises(ReportError):
        record_repeat(one, repeat())
    with pytest.raises(ReportError):
        record_repeat(active, repeat())
    failed = finish_run(one, failure=MemoryError())
    assert len(failed.report["repeats"]) == 1
    assert not begin_run(plan, retry_of=one.run_id).report["repeats"]


@pytest.mark.parametrize(
    "patch",
    [
        dict(phase="warmup"),
        dict(phase="calibration"),
        dict(operation="texts"),
        dict(number=True),
        dict(speed=float("nan")),
        dict(duration_ns=0),
        dict(units=True),
        dict(token="secret"),
        dict(ram_internal_count=False),
        dict(cache="C:/tmp"),
    ],
)
def test_bad_repeat(plan, patch):
    active = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")
    with pytest.raises(ValueError):
        record_repeat(active, repeat() | patch)
    assert active.path.read_bytes() == canonical(active.report) + b"\n"


@pytest.mark.parametrize("delta", [1e-6, 1e-4, 0.01, -0.01])
def test_strict_controls(plan, delta):
    run = checkpoint(begin_run(plan), "checks")
    doc = finish_run(run, checks=checks(plan, delta)).report
    check = doc["checks"]["comparisons"]["control"]
    assert doc["status"] == "failed" and doc["review_required"] and doc["error"]["code"] == 5
    assert check["numeric_ok"] is (abs(delta) <= 1e-4)
    if delta > 0:
        assert doc["error"]["reason"] == "rank_mismatch"
        assert check["inversions"][0]["positions"] == [[1, 2], [2, 1]]
    assert ("numeric_mismatch" in doc["error"]["violations"]) is (abs(delta) > 1e-4)
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_incomplete(plan):
    run = checkpoint(begin_run(plan), "checks")
    with pytest.raises(ReportError):
        finish_run(run)
    with pytest.raises(ReportError):
        checkpoint(run, "verify")
    info = checks(plan)
    info["parameters_after"] = "0" * 64
    assert finish_run(run, checks=info).report["error"]["reason"] == "parameter_mismatch"


def stream(feature):
    yield EmbeddingBatch(feature.ids, np.eye(len(feature.ids), 512, dtype="<f4"))


def publish_all(run):
    if run.plan.pilot:
        text = publish(run.plan.texts, stream(run.plan.texts), run.producer(0))
        return (text, *(runs._ref(entry) for entry in run.report["features"]))
    return tuple(publish(p, stream(p), run.producer(n)) for p, n in run.plan.slots())


def ready(plan):
    run = checkpoint(begin_run(plan), "checks", checks=checks(plan))
    summary = {}
    if plan.pilot:
        run = checkpoint(run, "measure")
        for op, count in OPS.items():
            for n in range(1, count + 1):
                output = None
                if op == "gallery_build":
                    output = publish(plan.images, stream(plan.images), run.producer(n))
                run = record_repeat(run, repeat(op, n), output=output)
            summary[op] = dict(
                median_ns=100,
                mean_ns=100.0,
                min_ns=100,
                max_ns=100,
                std_ns=0.0,
                median_speed=repeat(op)["speed"],
                ram_max_observed=30,
                peak_allocated=20,
                peak_reserved=30,
            )
    return checkpoint(run, "verify"), summary


def complete(plan):
    run, summary = ready(plan)
    refs = publish_all(run)
    return finish_run(run, refs=refs, summary=summary), refs


def test_three_builds(plan, monkeypatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    assert len({r.feature_version for r in refs[1:]}) == 1
    assert len({r.run_sha256 for r in refs[1:]}) == 3
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)
    for wrong in (refs[:-1], (*refs[:-1], refs[-2]), refs[::-1]):
        with pytest.raises(ReportError):
            finish_run(run, refs=wrong, summary=summary)
    assert json.loads(run.path.read_bytes())["status"] == "running"
    finished = finish_run(run, refs=refs, summary=summary)
    assert finished.report["status"] == "completed"
    assert len(finished.report["files"]) == 16
    assert len(finished.report["repeats"]) == 23
    with pytest.raises(ReportError):
        finish_run(run, failure=RuntimeError())

    def forbidden(*args, **kwargs):
        pytest.fail("Запрещённое чтение или кодирование")

    monkeypatch.setattr("clip_lab.clip_encoder.open_encoder", forbidden)
    monkeypatch.setattr("clip_lab.datasets.base.read_lock", forbidden)
    monkeypatch.setattr("clip_lab.datasets.load_references", forbidden)
    restored = read_completed(RunPlan(**setup(plan.root)), run.run_id)
    assert restored.refs == refs
    for (feature, build), ref in zip(plan.slots(), restored.refs, strict=True):
        assert ref.build == build
        with open_verified(ref, Expected(feature, restored.creator(ref))) as view:
            np.testing.assert_array_equal(view.vectors, np.eye(len(feature.ids), 512))
    path = location(plan.images, refs[1]) / "run.json"
    path.write_bytes((location(plan.images, refs[2]) / "run.json").read_bytes())
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_tamper_completed(plan):
    run, refs = complete(plan)
    raw = run.path.read_bytes()

    def bad(doc):
        run.path.write_bytes(canonical(doc) + b"\n")
        with pytest.raises(ReportError):
            read_completed(plan, run.run_id)

    for patch in (
        dict(config_sha256="0" * 64),
        dict(schema_version=True),
        dict(phase="model"),
        dict(finished_utc=None),
        dict(finished_utc="2001-01-01T00:00:00.000000Z"),
        dict(review_required=0),
        dict(error={}),
        dict(retry_of=run.run_id),
        dict(features=run.report["features"][:-1]),
        dict(repeats=run.report["repeats"][:-1]),
        dict(files=[]),
        dict(checks=None),
        dict(summary={}),
        dict(extra=True),
    ):
        bad(run.report | patch)
    doc = run.report
    doc["effective"]["batch_size"] = 16
    doc["config_sha256"] = fingerprint(doc["effective"])
    bad(doc)
    for field, value in (
        ("role", "reused"),
        ("build", 2),
        ("scope", "science"),
        ("modality", "texts"),
        ("run_id", str(uuid4())),
        ("manifest_sha256", "0" * 64),
        ("run_sha256", "1" * 64),
        ("compatibility_key", "2" * 64),
        ("content_fingerprint", "3" * 64),
        ("feature_version", "4" * 64),
    ):
        doc = run.report
        doc["features"][1][field] = value
        bad(doc)
    for path in ("../escape", "C:/data", "runs/report.json", "features/other"):
        doc = run.report
        doc["files"][0]["path"] = path
        bad(doc)
    for target, source in ((9, 8), (10, 9), (22, 21)):
        doc = run.report
        doc["repeats"][target] = doc["repeats"][source]
        bad(doc)
    doc = run.report
    doc["checks"]["comparisons"]["control"]["ranks"]["image"]["i"]["orders"][1].reverse()
    bad(doc)
    doc = run.report
    doc["checks"]["parameters_after"] = "3" * 64
    bad(doc)
    doc = run.report
    doc["summary"]["texts"]["std_ns"] = 1
    bad(doc)
    doc = run.report
    doc["repeats"][-1]["run_sha256"] = refs[1].run_sha256
    bad(doc)
    run.path.write_bytes(b'{"schema_version":1,' + raw[1:])
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)
    run.path.write_bytes(raw)
    (location(plan.images, refs[2]) / "embeddings.npy").unlink()
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_author_from_disk(tmp_path):
    original = RunPlan(**setup(tmp_path, False))
    author, refs = complete(original)
    consumer = RunPlan(**setup(tmp_path, False, refs))
    run, summary = ready(consumer)
    authors = {author.run_id: original}

    def lookup(version):
        report = read_completed(original, author.run_id)
        return report.creator(next(r for r in refs if r.feature_version == version))

    winners = tuple(
        publish(p, stream(p), replace(run.producer(n), lookup=lookup)) for p, n in consumer.slots()
    )
    assert winners == refs
    with pytest.raises(ReportError):
        finish_run(run, refs=refs, summary=summary)
    end = finish_run(run, refs=winners, authors=authors, summary=summary)
    assert all(x["role"] == "reused" for x in end.report["features"])
    verified = read_completed(consumer, run.run_id, authors=authors)
    with pytest.raises(ReportError):
        verified.creator(refs[0])
    for change in (dict(role="created"), dict(run_id=run.run_id)):
        doc = end.report
        doc["features"][0].update(change)
        end.path.write_bytes(canonical(doc) + b"\n")
        with pytest.raises(ReportError):
            read_completed(consumer, run.run_id, authors=authors)
    end.path.write_bytes(canonical(end.report) + b"\n")
    for status in ("running", "failed", "interrupted"):
        author.path.write_bytes(canonical(author.report | dict(status=status)) + b"\n")
        with pytest.raises(ReportError):
            read_completed(consumer, run.run_id, authors=authors)
    author.path.unlink()
    with pytest.raises(ReportError):
        verified.creator(refs[0])
    with pytest.raises(ReportError):
        read_completed(consumer, run.run_id, authors=authors)


def test_orphan_after_rename(plan, monkeypatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError(errno.ENOSPC, "disk")

        patch.setattr(runs.os, "replace", fail)
        with pytest.raises(OSError):
            finish_run(run, refs=refs, summary=summary)
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)
    assert json.loads(run.path.read_bytes())["status"] == "running"
    assert location(plan.images, refs[1]).exists()
    with pytest.raises(UnconfirmedOrigin):
        open_verified(refs[1], Expected(plan.images, None))


def test_report_links(tmp_path, monkeypatch):
    plan = RunPlan(**setup(tmp_path, False))
    run, _ = complete(plan)
    with pytest.raises(ReportError):
        read_completed(plan, "../outside")
    with monkeypatch.context() as patch:
        patch.setattr(type(run.path), "is_junction", lambda path: path == run.path.parent)
        with pytest.raises(ReportError):
            read_completed(plan, run.run_id)
    # Создание жёстких ссылок может быть запрещено политикой Windows.
    from types import SimpleNamespace

    original = type(run.path).lstat

    def linked(path):
        result = original(path)
        if path == run.path:
            return SimpleNamespace(st_mode=result.st_mode, st_nlink=2, st_dev=result.st_dev)
        return result

    monkeypatch.setattr(type(run.path), "lstat", linked)
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


@pytest.mark.parametrize(
    ("exc", "reason"),
    [
        (MemoryError("private"), "ram"),
        (torch.cuda.OutOfMemoryError("private"), "cuda_oom"),
        (OSError(errno.ENOMEM, "private"), "ram"),
        (OSError(errno.ENOSPC, "private"), "disk"),
        (PermissionError("private"), "write"),
        (KeyboardInterrupt("private"), "interrupt"),
    ],
)
def test_failure_in_generator(plan, exc, reason):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")

    def fault():
        yield EmbeddingBatch(plan.images.ids[:32], np.eye(32, 512, dtype="<f4"))
        raise exc

    with pytest.raises((StoreError, KeyboardInterrupt)) as raised:
        publish(plan.images, fault(), run.producer(1))
    original = raised.value
    if reason == "interrupt":
        assert original is exc
    else:
        assert original.__cause__ is exc
    end = finish_run(run, failure=original)
    info = end.report["error"]
    assert end.report["status"] == ("interrupted" if reason == "interrupt" else "failed")
    assert (
        info["code"]
        == classify_error(original, "measure")
        == {"interrupt": 130, "write": 5}.get(reason, 4)
    )
    assert info["reason"] == reason and info["publication_phase"] == "write"
    assert info["batch"] == 2 and info["build"] == 1 and info["phase"] == "measure"
    assert (plan.root / info["staging"]) == original.staging and original.staging.is_dir()
    assert b"private" not in end.path.read_bytes() and str(plan.root) not in end.path.read_text()
    assert end.report["config"]["batch_size"] == 32
    retry = begin_run(plan, retry_of=end.run_id)
    assert finish_run(retry, failure=original).report["error"]["staging"] is None


@pytest.mark.parametrize("stage", ["reserve", "rename", "cleanup"])
def test_interrupt_paths(plan, monkeypatch, stage):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "publish")
    rename = storage._rename

    def interrupt(*args):
        if stage == "rename":
            rename(*args)
        raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        if stage == "reserve":
            patch.setattr(storage, "uuid4", interrupt)
        elif stage == "rename":
            patch.setattr(storage, "_rename", interrupt)
        else:
            patch.setattr(type(run.path), "rmdir", interrupt)
        with pytest.raises(KeyboardInterrupt) as caught:
            publish(plan.images, stream(plan.images), run.producer(1))
    end = finish_run(run, failure=caught.value)
    info = end.report["error"]
    assert info["publication_phase"] == stage and info["code"] == 130
    if stage == "reserve":
        assert info["staging"] is info["destination"] is None
    else:
        assert (plan.root / info["staging"]).is_dir()
        assert (plan.root / info["destination"] / "run.json").is_file()
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_codes():
    assert classify_error(ValueError(), "arguments") == 2
    assert classify_error(OSError(), "input") == 3
    assert classify_error(ReportError(), "verify") == 3
    assert classify_error(UnconfirmedOrigin(), "publish") == 3
    assert classify_error(RuntimeError("CUDA out of memory"), "write") == 5
    assert classify_error(RuntimeError(), "compute") == 4
    assert classify_error(RuntimeError(), "measure") == 5
    assert classify_error(RuntimeError(), "unknown") == 1
    assert classify_error(TimeoutError(), "measure") == 4
    for win, reason in ((112, "disk"), (1455, "ram")):
        error = OSError()
        error.winerror = win
        wrapper = RuntimeError()
        wrapper.__cause__ = error
        assert (
            runs._reason(wrapper, "publish") == reason and classify_error(wrapper, "publish") == 4
        )


def test_early_failure_with_inversions(plan):
    failed = checkpoint(begin_run(plan), "checks", checks=checks(plan, 1e-6))
    assert (
        failed.report["status"] == "failed" and failed.report["error"]["reason"] == "rank_mismatch"
    )


def test_invalid_plan_and_paths(tmp_path):
    for change in (
        dict(batch_size=True),
        dict(seed=False),
        dict(secret="private"),
        dict(verified_part="../outside"),
        dict(model_config="C:/config.json"),
    ):
        args = setup(tmp_path)
        args["config"].update(change)
        with pytest.raises(ValueError):
            RunPlan(**args)
    assert not (tmp_path / "runs").exists()


def test_earlier_build_retained(plan):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")
    for op in ("image_batch", "texts"):
        for n in range(1, 11):
            run = record_repeat(run, repeat(op, n))
    with pytest.raises(ReportError):
        record_repeat(run, repeat("gallery_build"))
    ref = publish(plan.images, stream(plan.images), run.producer(1))
    first = record_repeat(run, repeat("gallery_build"), output=ref)
    end = finish_run(first, failure=MemoryError())
    assert len(end.report["files"]) == 4
    assert end.report["features"][0]["run_sha256"] == ref.run_sha256
    assert end.report["repeats"][-1]["run_sha256"] == ref.run_sha256
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_failed_measurement(plan):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")
    row = repeat() | dict(
        status="failed",
        ram_errors=[dict(kind="internal", offset_ns=1, code=5)],
        speed=None,
        ram_max_observed=None,
    )
    run = record_repeat(run, row)
    with pytest.raises(ReportError):
        record_repeat(run, repeat(n=2))
    end = finish_run(run, failure=OSError())
    assert end.report["error"]["code"] == 5
    assert end.report["repeats"][0]["ram_max_observed"] is None


def test_stale_proof_and_missing_file(tmp_path):
    plan = RunPlan(**setup(tmp_path, False))
    run, refs = complete(plan)
    report = read_completed(plan, run.run_id)
    run.path.unlink()
    with pytest.raises(ReportError):
        report.creator(refs[0])


def test_reader_in_fresh_process(tmp_path):
    import subprocess
    import sys

    args = setup(tmp_path, False)
    run, _ = complete(RunPlan(**args))
    for key in ("images", "texts"):
        feature = args[key]
        source = inputs(tmp_path, key)
        source.pop("root")
        source["records"] = feature.records
        args[key] = source
    program = r"""
import json,sys
from pathlib import Path
def guard(event,args):
    blocked=("datasets.lock.json","labels.csv","references.csv")
    if event=="open" and str(args[0]).endswith(blocked):
        raise AssertionError("Запрещённое чтение")
sys.addaudithook(guard)
from clip_lab.artifacts import RunPlan,read_completed
from clip_lab.feature_store import FeaturePlan
data=json.load(sys.stdin)
for key in ("images","texts"):
    data[key]=FeaturePlan(root=Path(sys.argv[1])/"features",**data[key])
report=read_completed(RunPlan(**data),sys.argv[2])
assert len(report.refs)==2
assert not set(sys.modules).intersection({"torch","transformers","clip_lab.clip_encoder"})
"""
    subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), run.run_id],
        input=canonical(args),
        check=True,
    )
