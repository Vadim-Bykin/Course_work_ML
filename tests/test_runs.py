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
from clip_lab.experiments import measurements as meter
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


def control():
    return dict(
        images=["i"],
        texts=["a", "b"],
        before=("single", "cuda", 1),
        after=("batch", "cuda", 32),
        atol=1e-4,
        rtol=0,
        limits=dict(components=1e-5),
        diagnostics=[],
        shapes=dict(components=[1, 512]),
    )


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
        comparisons=dict(control=control()),
    )


def checks(plan, delta=0.0, *, spec=None, score=0.0):
    if spec is None:
        spec = control()
    before, after = spec["before"], spec["after"]
    a = torch.tensor([[score, score]], dtype=torch.float64)
    b = torch.tensor([[score, score + delta]], dtype=torch.float64)
    comparison = compare_scores(
        a, b, ("i",), ("a", "b"), before, after, atol=spec["atol"], rtol=spec["rtol"]
    )
    comparison.update(
        scores=[a.tolist(), b.tolist()],
        before=before,
        after=after,
        deltas={
            k: dict(
                max=spec["limits"].get(k, 3.0),
                at=[n - 1, m - 1],
                numeric_ok=True if k in spec["limits"] else None,
            )
            for k, (n, m) in spec["shapes"].items()
        },
    )
    ids = plan.images.ids
    batches = dict(ids=[ids[i : i + 32] for i in range(0, len(ids), 32)])
    if plan.pilot:
        batches["tail_ids"] = [ids[:-1][i : i + 32] for i in range(0, 127, 32)]
    return dict(
        parameters_before="f" * 64,
        parameters_after=None if plan.pilot else "f" * 64,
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
    with pytest.raises(ReportError):
        finish_run(run, checks=info)
    technical = RunPlan(**setup(plan.root, False))
    run = checkpoint(begin_run(technical), "checks")
    info = checks(technical)
    info["parameters_after"] = "0" * 64
    assert finish_run(run, checks=info).report["error"]["reason"] == "parameter_mismatch"


def stream(feature):
    yield EmbeddingBatch(feature.ids, np.eye(len(feature.ids), 512, dtype="<f4"))


def publish_all(run):
    if run.plan.pilot:
        text = publish(run.plan.texts, stream(run.plan.texts), run.producer(0))
        return (text, *(runs._ref(entry) for entry in run.report["features"]))
    return tuple(publish(p, stream(p), run.producer(n)) for p, n in run.plan.slots())


def ready(plan, info=None):
    run = checkpoint(begin_run(plan), "checks", checks=checks(plan) if info is None else info)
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


def complete(plan, info=None):
    run, summary = ready(plan, info)
    refs = publish_all(run)
    return finish_run(
        run, refs=refs, summary=summary, parameters_after="f" * 64 if plan.pilot else None
    ), refs


def test_three_builds(plan, monkeypatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    assert len({r.feature_version for r in refs[1:]}) == 1
    assert len({r.run_sha256 for r in refs[1:]}) == 3
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)
    for wrong in (refs[:-1], (*refs[:-1], refs[-2]), refs[::-1]):
        with pytest.raises(ReportError):
            finish_run(run, refs=wrong, summary=summary, parameters_after="f" * 64)
    assert json.loads(run.path.read_bytes())["status"] == "running"
    finished = finish_run(run, refs=refs, summary=summary, parameters_after="f" * 64)
    assert finished.report["status"] == "completed"
    assert finished.report["checks"]["parameters_before"] == "f" * 64
    assert finished.report["checks"]["parameters_after"] == "f" * 64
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
    for value in (None, "3" * 64):
        doc["checks"]["parameters_after"] = value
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
            finish_run(run, refs=refs, summary=summary, parameters_after="f" * 64)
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
    assert b"private" not in end.path.read_bytes() and str(plan.root) not in end.path.read_text(
        encoding="utf-8"
    )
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
    assert classify_error(ReportError(), "config") == 2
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


@pytest.mark.parametrize("pilot", [False, True])
def test_reader_in_fresh_process(tmp_path, pilot):
    import subprocess
    import sys

    args = setup(tmp_path, pilot)
    plan = RunPlan(**args)
    run, _ = complete(plan)
    refusal = finish_run(begin_run(plan), failure=MemoryError())
    assert_denied(refusal)
    for key in ("images", "texts"):
        feature = args[key]
        source = inputs(tmp_path, key, feature.scope)
        if pilot and key == "images":
            source["source"].update(dataset_id="bloodmnist_224", selection="first-by-id")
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
from clip_lab.artifacts import ReportError,RunPlan,read_completed
from clip_lab.feature_store import FeaturePlan
data=json.load(sys.stdin)
for key in ("images","texts"):
    data[key]=FeaturePlan(root=Path(sys.argv[1])/"features",**data[key])
plan=RunPlan(**data)
report=read_completed(plan,sys.argv[2])
assert len(report.refs)==(4 if plan.pilot else 2)
try:
    read_completed(plan,sys.argv[3])
except ReportError:
    pass
else:
    raise AssertionError("Допущен отказ")
assert not set(sys.modules).intersection({"torch","transformers","clip_lab.clip_encoder"})
"""
    subprocess.run(
        [sys.executable, "-c", program, str(tmp_path), run.run_id, refusal.run_id],
        input=canonical(args),
        check=True,
    )


def test_pilot_hash_order(plan):
    run = checkpoint(begin_run(plan), "checks")
    early = checks(plan) | dict(parameters_after="f" * 64)
    with pytest.raises(ReportError):
        checkpoint(run, "checks", checks=early)
    active = checkpoint(run, "checks", checks=checks(plan))
    with pytest.raises(ReportError):
        checkpoint(active, "checks", checks=checks(plan))
    measure = checkpoint(active, "measure")
    with pytest.raises(ReportError):
        finish_run(measure, parameters_after="f" * 64)
    short = checkpoint(record_repeat(measure, repeat()), "verify")
    with pytest.raises(ReportError, match="D09"):
        finish_run(short, parameters_after="0" * 64)
    interrupted = finish_run(short, failure=KeyboardInterrupt())
    assert interrupted.report["checks"]["parameters_after"] is None
    with pytest.raises(ReportError):
        read_completed(plan, short.run_id)


def test_pilot_final_hash(plan):
    run, summary = ready(plan)
    refs = publish_all(run)
    initial = run.path.read_bytes()
    doc = json.loads(initial)
    assert len(doc["repeats"]) == 23 and doc["checks"]["parameters_after"] is None
    assert doc["checks"]["parameters_before"] == "f" * 64
    for extra in ({}, dict(checks=checks(plan)), dict(parameters_after="bad")):
        with pytest.raises(ReportError):
            finish_run(run, refs=refs, summary=summary, **extra)
    assert run.path.read_bytes() == initial
    end = finish_run(run, parameters_after="0" * 64, refs=refs, summary=summary)
    failed = json.loads(end.path.read_bytes())
    assert failed["checks"] == doc["checks"] | dict(parameters_after="0" * 64)
    assert failed["repeats"] == doc["repeats"]
    assert failed["features"][1:] == doc["features"] and len(failed["files"]) == 16
    assert failed["status"] == "failed" and failed["error"]["reason"] == "parameter_mismatch"
    assert failed["error"]["code"] == 5
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)
    with pytest.raises(ReportError, match="устаревшая"):
        finish_run(run, parameters_after="f" * 64, refs=refs, summary=summary)
    assert end.path.read_bytes() == canonical(failed) + b"\n"


def test_technical_both_hashes(tmp_path):
    plan = RunPlan(**setup(tmp_path, False))
    run = checkpoint(begin_run(plan), "checks", checks=checks(plan) | dict(parameters_after=None))
    with pytest.raises(ReportError):
        checkpoint(run, "verify")
    with pytest.raises(ReportError):
        finish_run(run, parameters_after="f" * 64)


def device_comparison():
    return control() | dict(
        before=("batch", "cpu", 32),
        after=("batch", "cuda", 32),
        rtol=1e-3,
        limits={},
        diagnostics=["components", "raw"],
        shapes=dict(components=[1, 512], raw=[2, 512]),
    )


def comparison_inputs(root, spec):
    args = setup(root, False)
    args["comparisons"]["control"] = spec
    return RunPlan(**args)


def reject_comparison(plan, info, run, mutate):
    bad = json.loads(canonical(info))
    mutate(bad["comparisons"]["control"])
    with pytest.raises(ReportError):
        checkpoint(begin_run(plan), "checks", checks=bad)
    doc = run.report
    doc["checks"] = bad
    run.path.write_bytes(canonical(doc) + b"\n")
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_modes_scores_and_coordinates(tmp_path):
    plan = RunPlan(**setup(tmp_path, False))
    info = checks(plan)
    run, _ = complete(plan, info)
    for mutate in (
        lambda c: c.update(after=c["before"]),
        lambda c: c.update(before=["any", "cpu", 9999], after=["any", "cpu", 9999]),
        lambda c: c.update(before=["single", "cuda", True]),
        lambda c: c.update(after=["batch", "cpu", 32]),
        lambda c: c.update(after=["batch", "cuda", 31]),
        lambda c: c.update(scores=[[[2.0, 2.0]], [[2.0, 2.0]]]),
        lambda c: c["deltas"]["components"].update(at=[99999, 99999]),
        lambda c: c["deltas"]["components"].update(at=[0, 512]),
        lambda c: c["deltas"]["components"].update(at=[1, 0]),
        lambda c: c["deltas"]["components"].update(at=[-1, 0]),
        lambda c: c["deltas"]["components"].update(at=[0, False]),
        lambda c: c["deltas"]["components"].update(numeric_ok=None),
        lambda c: c["ranks"]["text"]["a"].update(orders=[[], []]),
    ):
        reject_comparison(plan, info, run, mutate)
    # Даже согласованное изменение режима и H в JSON не меняет доверенный план.
    doc = run.report
    for part in ("effective", "checks"):
        doc[part]["comparisons"]["control"]["after"] = ["batch", "cuda", 31]
    doc["config_sha256"] = fingerprint(doc["effective"])
    assert doc["config_sha256"] != run.report["config_sha256"]
    run.path.write_bytes(canonical(doc) + b"\n")
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


@pytest.mark.parametrize("sign", [-1, 1])
def test_same_mode_and_cosine_boundary(tmp_path, sign):
    import math

    from clip_lab.clip_encoder.validation import COS_TOL

    assert runs._COS_TOL == COS_TOL
    spec = control() | dict(before=("batch", "cuda", 16), after=("batch", "cuda", 16))
    plan = comparison_inputs(tmp_path, spec)
    limit = 1 + COS_TOL
    info = checks(plan, spec=spec, score=sign * limit)
    run, _ = complete(plan, info)
    assert read_completed(plan, run.run_id).report["checks"]["comparisons"]["control"]["rank_match"]
    outside = sign * math.nextafter(limit, math.inf)
    reject_comparison(plan, info, run, lambda c: c.update(scores=[[[outside, outside]]] * 2))


def test_diagnostics_and_required_cosines(tmp_path):
    spec = device_comparison()
    plan = comparison_inputs(tmp_path, spec)
    # Допуск относительно CPU нужен для этой ненулевой разности.
    info = checks(plan, -0.0004, spec=spec, score=0.5)
    run, _ = complete(plan, info)
    c = read_completed(plan, run.run_id).report["checks"]["comparisons"]["control"]
    assert c["acceptance_eligible"] and c["max"] > spec["atol"]
    assert c["deltas"]["raw"] == dict(max=3.0, at=[1, 511], numeric_ok=None)
    for mutate in (
        lambda c: c["deltas"].pop("raw"),
        lambda c: c["deltas"].update(extra=c["deltas"]["raw"]),
        lambda c: c["deltas"]["raw"].update(numeric_ok=False),
        lambda c: c["deltas"]["raw"].update(numeric_ok=True),
        lambda c: c["deltas"]["raw"].update(at=[2, 0]),
        lambda c: c["deltas"]["raw"].update(max=-1.0),
        lambda c: c["deltas"]["raw"].update(secret="x"),
        lambda c: c["deltas"]["raw"].pop("at"),
        lambda c: c.update(numeric_ok=None),
    ):
        reject_comparison(plan, info, run, mutate)
    bad = checks(plan, -0.001, spec=spec, score=0.5)
    failed = checkpoint(begin_run(plan), "checks", checks=bad)
    assert failed.report["error"]["violations"] == ["numeric_mismatch"]


def test_required_delta_and_optional_diagnostics(tmp_path):
    spec = control() | dict(diagnostics=["raw"], shapes=dict(components=[1, 512], raw=[1, 512]))
    plan = comparison_inputs(tmp_path, spec)
    info = checks(plan, spec=spec)
    info["comparisons"]["control"]["deltas"]["components"].update(max=1.1e-5, numeric_ok=False)
    failed = checkpoint(begin_run(plan), "checks", checks=info)
    assert failed.report["status"] == "failed"
    assert failed.report["error"]["violations"] == ["numeric_mismatch"]


def test_only_cosines(tmp_path):
    spec = control() | dict(before=("batch", "cuda", 32), limits={}, shapes={})
    plan = comparison_inputs(tmp_path, spec)
    run, _ = complete(plan, checks(plan, spec=spec))
    assert (
        read_completed(plan, run.run_id).report["checks"]["comparisons"]["control"]["deltas"] == {}
    )


@pytest.mark.parametrize(
    "patch",
    [
        dict(before=["single", "cpu", False]),
        dict(after=["batch", "gpu", 32]),
        dict(diagnostics=["components"]),
        dict(diagnostics=["raw", "raw"]),
        dict(shapes=dict(components=[0, 512])),
        dict(shapes=dict(components=[1, True])),
        dict(shapes={}),
        dict(limits=dict(components=None)),
        dict(atol=None),
    ],
)
def test_bad_comparison_plan(tmp_path, patch):
    with pytest.raises(ReportError):
        comparison_inputs(tmp_path, control() | patch)


@pytest.mark.parametrize("phase", ["model", "checks", "verify"])
@pytest.mark.parametrize(
    ("fault", "reason", "code"),
    [
        (PermissionError, "write", 5),
        (lambda: OSError(errno.ENOSPC, "full"), "disk", 4),
        (MemoryError, "ram", 4),
        (KeyboardInterrupt, "interrupt", 130),
    ],
)
def test_checkpoint_write_context(tmp_path, phase, fault, reason, code, monkeypatch):
    plan = RunPlan(**setup(tmp_path, False))
    run = checkpoint(begin_run(plan), "model")
    if phase != "model":
        run = checkpoint(run, "checks", checks=checks(plan))
    if phase == "verify":
        run = checkpoint(run, "verify")
    previous = run.path.read_bytes()
    cause = fault()

    def fail(*args):
        raise cause

    with monkeypatch.context() as patch:
        patch.setattr(runs.os, "replace", fail)
        with pytest.raises(type(cause)) as caught:
            checkpoint(run, phase)
    assert caught.value is cause and run.path.read_bytes() == previous
    assert classify_error(cause, phase) == classify_error(cause, "write") == code
    end = finish_run(run, failure=caught.value)
    doc = json.loads(end.path.read_bytes())
    assert doc["status"] == ("interrupted" if code == 130 else "failed")
    assert doc["error"]["phase"] == phase
    assert (doc["error"]["reason"], doc["error"]["code"]) == (reason, code)
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_input_and_stale_not_write(tmp_path, monkeypatch):
    plan = RunPlan(**setup(tmp_path, False))
    old = begin_run(plan)
    current = checkpoint(old, "checks", checks=checks(plan))
    with pytest.raises(ReportError) as caught:
        checkpoint(old, "model")
    assert classify_error(caught.value, "write") == 3
    run = checkpoint(current, "verify")

    def denied(*args):
        raise PermissionError()

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_read", denied)
        with pytest.raises(PermissionError) as error:
            checkpoint(run, "verify")
    assert classify_error(error.value, "verify") == 3
    info = finish_run(run, failure=error.value).report["error"]
    assert info["code"] == 3 and info["reason"] == "input"


def test_secondary_error_keeps_primary(plan, monkeypatch):
    run = checkpoint(begin_run(plan), "model")
    previous = run.path.read_bytes()

    def fail(*args):
        raise OSError(errno.ENOSPC, "secondary")

    primary = PermissionError()

    def deny(*args):
        raise primary

    with monkeypatch.context() as patch:
        patch.setattr(runs.os, "replace", deny)
        with pytest.raises(PermissionError) as caught:
            checkpoint(run, "checks")
        patch.setattr(runs.os, "replace", fail)
        with pytest.raises(PermissionError) as again:
            finish_run(run, failure=caught.value)
    assert again.value is primary and primary.__notes__
    assert classify_error(again.value, "model") == 5
    assert run.path.read_bytes() == previous


def test_allocator_invariants(plan):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")
    for patch in (
        dict(allocated=19),
        dict(peak_allocated=31),
        dict(peak_allocated=9),
        dict(peak_reserved=14),
        dict(reserved=False),
    ):
        with pytest.raises(ReportError, match="VRAM"):
            record_repeat(run, repeat() | patch)
    equal = dict(allocated=20, reserved=20, peak_allocated=20, peak_reserved=20)
    assert record_repeat(run, repeat() | equal).report["repeats"][0]["reserved"] == 20
    end, _ = complete(plan)
    for patch in (dict(allocated=19), dict(peak_reserved=19)):
        doc = end.report
        doc["repeats"][0].update(patch)
        end.path.write_bytes(canonical(doc) + b"\n")
        with pytest.raises(ReportError, match="VRAM"):
            read_completed(plan, end.run_id)


def assert_denied(run):
    assert run.path.read_bytes() == canonical(run.report) + b"\n"
    with pytest.raises(ReportError):
        read_completed(run.plan, run.run_id)


def before_build(plan, build):
    run = checkpoint(checkpoint(begin_run(plan), "checks", checks=checks(plan)), "measure")
    for op in ("image_batch", "texts"):
        for n in range(1, 11):
            if n == 1:
                with pytest.raises(ReportError):
                    record_repeat(
                        run, repeat(op, n) | dict(encoded_rows=0, status="failed", speed=None)
                    )
                assert_denied(run)
            run = record_repeat(run, repeat(op, n))
    for n in range(1, build):
        ref = publish(plan.images, stream(plan.images), run.producer(n))
        run = record_repeat(run, repeat("gallery_build", n), output=ref)
    return run


def partial_failure(run, n, encoded, vram=None):
    policy = meter.Policy("gallery_build", run.run_id, "conditions", 32, 0, n)
    partial = meter.Repeat(policy, None, None, (), vram or meter.Vram(), encoded, failed=True)
    exc = MemoryError("SECRET C:/tmp")
    issues = (meter.Issue("operation", exc), meter.Issue("join", PermissionError("SECRET")))
    exc._measurement_failure = meter.Failure(partial, issues)
    return exc


@pytest.mark.parametrize("build,encoded", [(1, None), (3, 0), (1, 32), (3, 64), (1, 127), (3, 128)])
def test_partial_gallery(plan, build, encoded):
    run = before_build(plan, build)
    exc = partial_failure(run, build, encoded)
    row = meter.failure_of(exc).partial.row()
    assert row["encoded_rows"] == encoded
    for patch in (
        *[dict(encoded_rows=x) for x in (-1, 129, False, True, 32.0, "32")],
        dict(build=2),
        dict(speed=1),
        dict(run_sha256="a" * 64),
        dict(allocated=20, reserved=1),
    ):
        with pytest.raises(ReportError):
            record_repeat(run, row | patch)
        assert_denied(run)
    ref = publish(plan.images, stream(plan.images), run.producer(build))
    with pytest.raises(ReportError):
        record_repeat(run, row, output=ref)
    with pytest.raises(ReportError):
        record_repeat(run, repeat("gallery_build", build) | dict(encoded_rows=127), output=ref)
    assert_denied(run)
    run = record_repeat(run, row)
    with pytest.raises(ReportError):
        record_repeat(run, repeat("gallery_build", build + 1))
    assert_denied(run)
    end = finish_run(run, failure=exc, published=ref if encoded == 128 else None)
    doc = end.report
    assert doc["status"] == "failed" and doc["summary"] is None
    assert doc["repeats"][-1] == row | dict(run_sha256=None)
    assert len(doc["repeats"]) == 20 + build and len(doc["features"]) == build - 1
    assert doc["error"]["reason"] == "ram" and b"SECRET" not in end.path.read_bytes()
    info = doc["error"]["measurement"]
    assert [i["stage"] for i in info["issues"]] == ["operation", "join"]
    if encoded == 128:
        assert info["published"]["run_sha256"] == ref.run_sha256
        with pytest.raises(UnconfirmedOrigin):
            open_verified(ref, Expected(plan.images, None))
    assert_denied(end)


@pytest.mark.parametrize("invalid", [False, True])
def test_failure_without_checkpoint(plan, invalid):
    run = before_build(plan, 1)
    ref = publish(plan.images, stream(plan.images), run.producer(1))
    exc = partial_failure(run, 1, 128, meter.Vram(19, 15) if invalid else meter.Vram())
    end = finish_run(run, failure=exc, published=ref)
    doc = end.report
    assert doc["error"]["code"] == 4 and not doc["features"] and not doc["files"]
    info = doc["error"]["measurement"]
    assert info["published"]["run_sha256"] == ref.run_sha256
    if invalid:
        assert info["rejected_partial"]["readings"] == dict(
            allocated=19, reserved=15, encoded_rows=128
        )
        assert len(doc["repeats"]) == 20
    else:
        assert doc["repeats"][-1] == meter.failure_of(exc).partial.row() | dict(run_sha256=None)
    assert_denied(end)


def corrupt_output(plan, refs, index):
    feature = plan.slots()[index][0]
    with (location(feature, refs[index]) / "embeddings.npy").open("ab") as stream:
        stream.write(b"SECRET")


@pytest.mark.parametrize("index", [0, 2])
@pytest.mark.parametrize("mismatch", [True, False])
def test_output_failure(plan, index, mismatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    corrupt_output(plan, refs, index)
    sha = ("0" if mismatch else "f") * 64
    end = finish_run(run, refs=refs, summary=summary, parameters_after=sha)
    assert_denied(end)
    doc = end.report
    assert doc["status"] == "failed" and doc["review_required"] is True
    assert doc["checks"] == run.report["checks"] | dict(parameters_after=sha)
    assert len(doc["repeats"]) == 23 and doc["repeats"] == run.report["repeats"]
    assert doc["summary"] is None
    assert [r["build"] for r in doc["features"]] == [i for i in range(4) if i != index]
    assert len(doc["files"]) == 12
    assert all(f"/{index}/" not in file["path"] for file in doc["files"])
    err = doc["error"]
    assert err["reason"] == ("parameter_mismatch" if mismatch else "input")
    assert err["code"] == (5 if mismatch else 3)
    assert err["outputs"] == [
        dict(
            modality=refs[index].modality,
            build=index,
            run_sha256=refs[index].run_sha256,
            reason="input",
            type="StoreError",
        )
    ]
    assert b"SECRET" not in end.path.read_bytes() and str(plan.root) not in end.path.read_text(
        encoding="utf-8"
    )
    for (feature, _), ref in zip(plan.slots(), refs, strict=True):
        with pytest.raises(UnconfirmedOrigin):
            open_verified(ref, Expected(feature, None))


def test_unwritable_failure(plan, monkeypatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    corrupt_output(plan, refs, 3)

    def deny(*args):
        raise OSError(errno.ENOSPC, "SECRET")

    monkeypatch.setattr(runs.os, "replace", deny)
    with pytest.raises(StoreError) as caught:
        finish_run(run, refs=refs, summary=summary, parameters_after="0" * 64)
    assert_denied(run)
    exc = caught.value
    assert exc.report_secondary == "disk"
    assert exc.report_diagnostic["reason"] == "parameter_mismatch"
    assert exc.report_diagnostic["outputs"][0]["build"] == 3
    assert exc.report_diagnostic["code"] == 5
    assert classify_error(exc, "verify") == 5
    assert "SECRET" not in str(exc.__notes__)


def test_output_interrupt(plan, monkeypatch):
    run, summary = ready(plan)
    refs = publish_all(run)
    corrupt_output(plan, refs, 0)
    original = storage._check_candidate

    def stop(feature, ref, owner):
        if ref.build == 2:
            raise KeyboardInterrupt()
        return original(feature, ref, owner)

    monkeypatch.setattr(storage, "_check_candidate", stop)
    end = finish_run(run, refs=refs, summary=summary, parameters_after="0" * 64)
    assert_denied(end)
    doc = end.report
    assert doc["status"] == "interrupted" and doc["error"]["code"] == 130
    assert doc["error"]["violations"] == ["parameter_mismatch"]
    assert [e["reason"] for e in doc["error"]["outputs"]] == ["input", "interrupt"]
    assert [f["build"] for f in doc["features"]] == [1]
    assert len(doc["repeats"]) == 23 and doc["checks"]["parameters_after"] == "0" * 64


def block_cleanup(monkeypatch, exc, *, damage=None):
    from pathlib import Path

    original = Path.rmdir

    def deny(path):
        if path.name != ".writing":
            return original(path)
        if damage:
            damage(path.parent / "report.json")
        raise exc

    monkeypatch.setattr(Path, "rmdir", deny)


@pytest.mark.parametrize("terminal", ["completed", "failed", "interrupted"])
def test_terminal_cleanup(tmp_path, monkeypatch, terminal):
    plan = RunPlan(**setup(tmp_path, False))
    run, summary = ready(plan)
    refs = publish_all(run)
    failure = {"completed": None, "failed": MemoryError(), "interrupted": KeyboardInterrupt()}[
        terminal
    ]
    block_cleanup(monkeypatch, PermissionError("SECRET C:/tmp"))
    try:
        if failure is not None:
            raise failure
    except (MemoryError, KeyboardInterrupt) as exc:
        end = finish_run(run, failure=exc)
    else:
        end = finish_run(run, summary=summary, refs=refs)
    assert end.report["status"] == terminal
    assert end.path.read_bytes() == canonical(end.report) + b"\n"
    assert len(end.warnings) == 1 and f"runs/{run.run_id}/.writing" in end.warnings[0]
    assert "SECRET" not in end.warnings[0] and b".writing" not in end.path.read_bytes()
    assert (end.path.parent / ".writing").is_dir()
    if terminal == "completed":
        assert read_completed(plan, run.run_id).report == end.report
    else:
        assert end.report["error"]["code"] == (4 if terminal == "failed" else 130)
        assert_denied(end)
    with pytest.raises(ReportError):
        finish_run(end, failure=RuntimeError())
    with pytest.raises(FileExistsError):
        checkpoint(run, "verify")
    assert end.path.read_bytes() == canonical(end.report) + b"\n"


@pytest.mark.parametrize("initial", [True, False])
def test_running_cleanup(plan, monkeypatch, initial):
    uid = uuid4()
    monkeypatch.setattr(runs, "uuid4", lambda: uid)
    run = None if initial else begin_run(plan)
    block_cleanup(monkeypatch, PermissionError())
    with pytest.raises(PermissionError) as caught:
        if initial:
            begin_run(plan)
        else:
            checkpoint(run, "model")
    exc = caught.value
    assert classify_error(exc, "model") == 5 and exc.report_status == "running"
    assert "не подтверждено" in str(exc.__notes__)
    path = plan.root / "runs" / str(uid) / "report.json"
    raw = path.read_bytes()
    assert raw == canonical(json.loads(raw)) + b"\n"
    assert json.loads(raw)["phase"] == ("preflight" if initial else "model")
    assert (path.parent / ".writing").is_dir()
    with pytest.raises(ReportError):
        read_completed(plan, str(uid))


def test_swap_and_cleanup(plan, monkeypatch):
    run = begin_run(plan)
    primary = PermissionError("swap")

    def fail(*args):
        raise primary

    monkeypatch.setattr(runs.os, "replace", fail)
    block_cleanup(monkeypatch, PermissionError("cleanup"))
    with pytest.raises(PermissionError) as caught:
        checkpoint(run, "model")
    assert caught.value is primary and primary.report_status is None
    assert ".writing" in str(primary.__notes__) and classify_error(primary, "model") == 5
    assert_denied(run)


@pytest.mark.parametrize("fault", ["bytes", "candidate", "valid_substitute"])
def test_recheck_after_cleanup(tmp_path, monkeypatch, fault):
    plan = RunPlan(**setup(tmp_path, False))
    run, summary = ready(plan)
    refs = publish_all(run)

    def damage(path):
        if fault == "bytes":
            path.write_bytes(b"{")
        elif fault == "candidate":
            corrupt_output(plan, refs, 1)
        else:
            doc = json.loads(path.read_bytes())
            doc["limitations"] = ["file_cache"]
            path.write_bytes(canonical(doc) + b"\n")

    block_cleanup(monkeypatch, PermissionError(), damage=damage)
    with pytest.raises(ReportError) as caught:
        finish_run(run, refs=refs, summary=summary)
    assert classify_error(caught.value, "verify") == 3
    assert caught.value.report_status == ("completed" if fault == "candidate" else None)
    if fault == "valid_substitute":
        assert read_completed(plan, run.run_id).report["limitations"] == ["file_cache"]
    else:
        with pytest.raises(ReportError):
            read_completed(plan, run.run_id)


@pytest.mark.parametrize(
    "exc,code",
    [
        (KeyboardInterrupt(), 130),
        (MemoryError(), 4),
        (OSError(errno.ENOSPC, "disk"), 4),
        (torch.cuda.OutOfMemoryError(), 4),
    ],
)
def test_cleanup_after_commit(tmp_path, monkeypatch, exc, code):
    plan = RunPlan(**setup(tmp_path, False))
    run, summary = ready(plan)
    refs = publish_all(run)
    block_cleanup(monkeypatch, exc)
    with pytest.raises(type(exc)) as caught:
        finish_run(run, refs=refs, summary=summary)
    assert caught.value is exc and classify_error(exc, "verify") == code
    assert exc.report_status == "completed" and "completed" in str(exc.__notes__)
    assert run.path.read_bytes() == canonical(read_completed(plan, run.run_id).report) + b"\n"


@pytest.mark.parametrize("failure", [False, True])
def test_interrupt_after_replace(tmp_path, monkeypatch, failure):
    plan = RunPlan(**setup(tmp_path, False))
    run, summary = ready(plan)
    refs = publish_all(run)
    swap = runs.os.replace

    def stop(source, path):
        swap(source, path)
        raise KeyboardInterrupt()

    monkeypatch.setattr(runs.os, "replace", stop)
    with pytest.raises(KeyboardInterrupt) as caught:
        finish_run(run, refs=refs, summary=summary, failure=MemoryError() if failure else None)
    raw = run.path.read_bytes()
    status = "failed" if failure else "completed"
    assert caught.value.report_status == json.loads(raw)["status"] == status
    assert classify_error(caught.value, "write") == 130
    assert status in str(caught.value.__notes__)
    if failure:
        with pytest.raises(ReportError):
            read_completed(plan, run.run_id)
    else:
        assert read_completed(plan, run.run_id).report == json.loads(raw)
    with pytest.raises(ReportError):
        finish_run(run, failure=RuntimeError())
    assert run.path.read_bytes() == raw


def test_competing_writer(plan, monkeypatch):
    run = begin_run(plan)
    swap = runs.os.replace
    lock = run.path.parent / ".writing"

    def compete(source, path):
        with pytest.raises(FileExistsError):
            checkpoint(run, "checks")
        assert lock.is_dir()
        assert_denied(run)
        swap(source, path)

    monkeypatch.setattr(runs.os, "replace", compete)
    updated = checkpoint(run, "model")
    assert not lock.exists()
    with pytest.raises(ReportError, match="устаревшая"):
        checkpoint(run, "checks")
    assert_denied(updated)


def test_replaced_lock(plan, monkeypatch):
    run = begin_run(plan)
    lock = run.path.parent / ".writing"
    swap = runs.os.replace

    def substitute(source, path):
        swap(source, path)
        lock.rename(lock.with_name("old"))
        lock.mkdir()

    monkeypatch.setattr(runs.os, "replace", substitute)
    with pytest.raises(ReportError, match="подмена") as caught:
        checkpoint(run, "model")
    assert lock.is_dir() and caught.value.report_status == "running"
    assert json.loads(run.path.read_bytes())["phase"] == "model"
    with pytest.raises(ReportError):
        read_completed(plan, run.run_id)


def test_measurement_failure_after_publication(plan):
    from test_measurements import fake_cuda, run_once

    run = before_build(plan, 1)
    policy = meter.Policy("gallery_build", run.run_id, "conditions", 32, 0, 1)
    published = []

    def build(_):
        ref = publish(plan.images, stream(plan.images), run.producer(1))
        published.append(ref)
        return meter.BuildResult(ref, 128)

    cuda = fake_cuda()
    cuda.max_memory_reserved.side_effect = PermissionError("SECRET")
    with pytest.raises(PermissionError) as caught:
        run_once(policy, action=build, values=(20, PermissionError("SECRET")), cuda=cuda)
    failure = caught.value
    row = meter.failure_of(failure).partial.row()
    assert row["ram_errors"] == [] and row["peak_reserved"] is None
    run = record_repeat(run, row)
    assert_denied(run)
    end = finish_run(run, failure=failure, published=published[0])
    assert_denied(end)
    doc = end.report
    assert doc["error"]["reason"] == "measurement" and b"SECRET" not in end.path.read_bytes()
    info = doc["error"]["measurement"]
    assert [i["stage"] for i in info["issues"]] == ["final", "peak_reserved"]
    assert info["published"]["run_sha256"] == published[0].run_sha256
    assert doc["repeats"][-1] == row | dict(run_sha256=None)
    assert doc["summary"] is None and not doc["features"]


@pytest.mark.parametrize("inside", [True, False], ids=["inside", "outside"])
@pytest.mark.parametrize(
    "error_type,status,reason,code",
    [
        (MemoryError, "failed", "ram", 4),
        (KeyboardInterrupt, "interrupted", "interrupt", 130),
        (RuntimeError, "failed", "measurement", 5),
    ],
)
def test_publication_error_context(plan, inside, error_type, status, reason, code):
    from test_measurements import fake_cuda, run_once

    run = before_build(plan, 2)
    policy = meter.Policy("gallery_build", run.run_id, "conditions", 32, 0, 2)
    published = []

    def build(_):
        ref = publish(plan.images, stream(plan.images), run.producer(2))
        published.append(ref)
        return meter.BuildResult(ref, 128)

    cuda = fake_cuda()
    cuda.max_memory_reserved.side_effect = error_type()
    try:
        run_once(policy, action=build, cuda=cuda)
    except error_type as exc:
        failure = exc
        (ref,) = published
        assert ref.run_id == run.run_id and ref.build == 2
        (location(plan.images, ref) / "embeddings.npy").unlink()
        if inside:
            end = finish_run(run, failure=exc, published=ref)
    else:
        pytest.fail("Ожидался сбой измерителя после публикации")
    if not inside:
        end = finish_run(run, failure=failure, published=ref)

    assert_denied(end)
    doc = json.loads(end.path.read_bytes())
    error = doc["error"]
    assert (doc["status"], error["reason"], error["code"]) == (status, reason, code)
    assert doc["features"] == run.report["features"] and doc["features"][0]["build"] == 1
    assert doc["files"] == run.report["files"] and len(doc["files"]) == 4
    assert len(doc["repeats"]) == 22 and doc["repeats"][:-1] == run.report["repeats"]
    last = doc["repeats"][-1]
    assert last == meter.failure_of(failure).partial.row() | dict(run_sha256=None)
    assert last["status"] == "failed" and last["build"] == 2 and last["encoded_rows"] == 128
    assert last["speed"] is None and doc["summary"] is None
    with pytest.raises(UnconfirmedOrigin):
        open_verified(ref, Expected(plan.images, None))
    info = error["measurement"]
    assert [issue["stage"] for issue in info["issues"]] == ["peak_reserved"]
    assert "published" not in info
    assert info["publication_error"] == "input"


def test_publication_error_resource(plan, monkeypatch):
    run = before_build(plan, 1)
    ref = publish(plan.images, stream(plan.images), run.producer(1))

    def deny(*args):
        raise StoreError("Проверка кандидата") from OSError(errno.ENOSPC, "disk")

    monkeypatch.setattr(storage, "_check_candidate", deny)
    try:
        raise partial_failure(run, 1, 128)
    except MemoryError as exc:
        end = finish_run(run, failure=exc, published=ref)
    assert_denied(end)
    error = end.report["error"]
    assert error["reason"] == "ram" and error["code"] == 4
    assert error["measurement"]["publication_error"] == "disk"


def test_publication_error_interrupt(plan, monkeypatch):
    run = before_build(plan, 1)
    ref = publish(plan.images, stream(plan.images), run.producer(1))
    interrupt = KeyboardInterrupt()

    def stop(*args):
        raise interrupt

    monkeypatch.setattr(storage, "_check_candidate", stop)
    with pytest.raises(KeyboardInterrupt) as caught:
        finish_run(run, failure=partial_failure(run, 1, 128), published=ref)
    assert caught.value is interrupt
    assert_denied(run)


def test_replace_before_interrupt(plan, monkeypatch):
    run = begin_run(plan)
    primary = PermissionError()

    def deny(*args):
        raise primary

    monkeypatch.setattr(runs.os, "replace", deny)
    block_cleanup(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as caught:
        checkpoint(run, "model")
    assert caught.value.__context__ is primary
    assert caught.value.report_status is None and classify_error(caught.value, "write") == 130
    assert_denied(run)
