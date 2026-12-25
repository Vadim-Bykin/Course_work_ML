"""D.2. Искусственные входы, модель, часы и память. Реальные B2, C1, A и хранилище."""

import hashlib
import json
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from datasets.test_pilot_input import CSV, EXTRACT, PROFILE, ROOT, make_inputs
from test_measurements import fake_cuda
from test_runs import setup

from clip_lab import runtime
from clip_lab.artifacts import runs
from clip_lab.clip_encoder import ClipSession
from clip_lab.clip_encoder.validation import parameter_hash
from clip_lab.datasets import DatasetError
from clip_lab.datasets import pilot_input as gate
from clip_lab.datasets import storage as dataset_storage
from clip_lab.experiments import measurements as meter
from clip_lab.experiments import pilot, pilot_checks, pilot_plan
from clip_lab.experiments.pilot_access import observe_pilot
from clip_lab.feature_store import storage
from scripts import check_clip

PIN = "9e3988a349f1538220a88f3f172fbbd0400fd605d1efc4e6e9701640d53a850f"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def synthetic(root):
    make_inputs(root)
    shutil.copyfile(ROOT / "configs/model.json", root / "configs/model.json")
    ids = sorted(
        sha(
            encode(
                [
                    "clip-lab-sample-v1",
                    "bloodmnist_224",
                    "10.5281/zenodo.10519652",
                    "train_images",
                    i,
                ]
            )
        )
        for i in range(130)
    )
    rows = (root / CSV).read_bytes().splitlines()
    for i, key in enumerate(ids):
        rows[i + 1] = rows[i + 1].replace(f"{i:064x}".encode(), key.encode(), 1)
    csv = b"\n".join(rows) + b"\n"
    (root / CSV).write_bytes(csv)
    extract = json.loads((root / EXTRACT).read_bytes()) | dict(split_sha256=sha(csv))
    (root / EXTRACT).write_bytes(encode(extract) + b"\n")
    profile = json.loads((root / PROFILE).read_bytes()) | dict(
        verified_part_sha256=sha(encode(extract)),
        ids_sha256=sha(encode(ids[:128])),
        tail_ids_sha256=sha(encode(ids[:127])),
    )
    (root / PROFILE).write_bytes(encode(profile) + b"\n")
    assert sha(encode(profile)) == PIN
    expected = tuple(
        sha(b'["RGB","uint8",2,3,3]' + bytes((i * 18 + j) % 256 for j in range(18)))
        for i in range(128)
    )
    return ids, expected


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.eval()

    def get_image_features(self, pixel_values, return_dict):
        return self.project(len(pixel_values))

    def get_text_features(self, input_ids, attention_mask, return_dict):
        return self.project(len(input_ids))

    def project(self, n):
        raw = torch.zeros((n, 512))
        raw[:, 0] = 1.0
        return SimpleNamespace(pooler_output=raw)

    def forward(self, pixel_values, input_ids, attention_mask, return_dict):
        i, t = self.project(len(pixel_values)), self.project(len(input_ids))
        logits = (i.pooler_output @ t.pooler_output.T) * self.logit_scale.exp()
        return SimpleNamespace(
            vision_model_output=i,
            text_model_output=t,
            image_embeds=i.pooler_output,
            text_embeds=t.pooler_output,
            logits_per_image=logits,
            logits_per_text=logits.T,
        )


class Processor:
    @property
    def tokenizer(self):
        return self

    def image_processor(self, images, **kwargs):
        return {
            "pixel_values": torch.tensor([float(im[0, 0, 0]) for im in images])[
                :, None, None, None
            ].expand(-1, 3, 224, 224)
        }

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[49406] + [ord(s[2])] * len(s.split()) + [49407] for s in texts]}

    def pad(self, encoded, **kwargs):
        rows = encoded["input_ids"]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([row + [49407] * (width - len(row)) for row in rows]),
            "attention_mask": torch.tensor(
                [[1] * len(row) + [0] * (width - len(row)) for row in rows]
            ),
        }


@pytest.fixture
def case(tmp_path, monkeypatch):
    ids, hashes = synthetic(tmp_path)
    monkeypatch.setattr(gate, "_ROOT", tmp_path)
    monkeypatch.setattr(gate, "_COUNT", 130)
    monkeypatch.setattr(gate, "_SHAPE", (2, 3, 3))
    monkeypatch.setattr(pilot_plan, "PROFILE", PIN)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    meta = setup(tmp_path)
    args = dict(code=meta["code"], environment=meta["environment"], rgb_sha256=hashes)
    return SimpleNamespace(root=tmp_path, ids=tuple(ids[:128]), args=args, events=[])


@pytest.fixture
def bench(case, monkeypatch):
    events = case.events
    runtime.configure_fp32(torch)
    original = torch.get_num_threads()
    torch.set_num_threads(1)

    def make(meta, device):
        events.append(("open", device))
        model = Model()
        session = ClipSession(
            model, Processor(), device, torch.device("cpu"), parameter_hash(model)
        )
        close = session.close

        def release():
            events.append(("close", device))
            close()

        session.close = release
        return session

    def wrap(name, func):
        def log(*args, **kwargs):
            events.append(name)
            return func(*args, **kwargs)

        return log

    measure = meter.measure

    def timed(action, data, policy):
        main = threading.current_thread()
        ticks = iter([99, 100, 200, 201])

        def clock():
            if threading.current_thread() != main:
                return 100
            t = next(ticks)
            if t in (100, 200):
                events.append((t, policy.operation, policy.phase, policy.number))
            return t

        return measure(
            action, data, policy, clock=clock, ram=Mock(side_effect=[20, 30]), cuda=fake_cuda()
        )

    check_file = dataset_storage._checked

    def hashed(directory, manifest, name):
        output = check_file(directory, manifest, name)
        events.append(name)
        return output

    monkeypatch.setattr(dataset_storage, "_checked", hashed)
    monkeypatch.setattr(pilot, "_open", make)
    monkeypatch.setattr(meter, "measure", timed)
    for module, key in [
        (pilot, "verify_train"),
        (pilot, "publish"),
        (runs, "record_repeat"),
        (storage, "_rename"),
        (runs, "finish_run"),
    ]:
        monkeypatch.setattr(module, key, wrap(key, getattr(module, key)))
    try:
        yield case
    finally:
        torch.set_num_threads(original)


def plan(case, trace, **options):
    return pilot.plan_pilot(pilot.PilotConfig(trace, **(case.args | options)))


def test_plan(case):
    with observe_pilot(case.root) as trace:
        p = plan(case, trace)
        assert p.batch_size == 32 and p.encoding_batches == 535
        assert p.run.images.ids == case.ids
        assert len(json.loads(p.comparisons)) == 58
        env = case.args["environment"] | dict(
            observed_kernel=dict(name="dynamic", method="trace", batch=32), kernel_reason=None
        )
        other = plan(case, trace, environment=env)
        assert p.run.images.compatibility_key == other.run.images.compatibility_key
        assert p.run.texts.compatibility_key == other.run.texts.compatibility_key
        assert not (case.root / "data/runs").exists() and not (case.root / "data/features").exists()
        assert not any(name.endswith((".csv", ".npy")) for _, name in trace._events)
        with pytest.raises(gate.ProfileError):
            plan(case, trace, overrides={"batch_size": 8})
        with pytest.raises(gate.ProfileError):
            pilot.run_pilot(replace(p))
    with pytest.raises(PermissionError):
        pilot.run_pilot(p)


def test_series(bench):
    with observe_pilot(bench.root) as trace:
        p = plan(bench, trace)
        result = pilot.run_pilot(p)
        assert result.status == "completed" and result.encoding_estimate_ns == 53500
        assert len(result.vectors_sha256) == 4
        report = json.loads((p.run.root / "runs" / result.run_id / "report.json").read_bytes())
        assert len(report["repeats"]) == 23 and len(report["files"]) == 16
        assert [x["build"] for x in report["features"]] == list(range(4))
        assert len({x["feature_version"] for x in report["features"][1:]}) == 1
        assert len({x["run_sha256"] for x in report["features"]}) == 4
        assert report["checks"]["access"] == [
            "verified_part",
            "splits/train.csv",
            "images/train.npy",
        ]
        assert [len(g) for g in report["checks"]["batches"]["tail_ids"]] == [32, 32, 32, 31]
        assert report["summary"]["texts"]["std_ns"] == 0
        assert report["summary"]["image_batch"]["median_speed"] == 320000000
        assert report["summary"]["gallery_build"]["ram_max_observed"] == 30
        assert report["limitations"] == ["file_cache", "coverage", "boundaries_only"]
        for row in report["repeats"]:
            assert [
                row[k] for k in ("allocated", "reserved", "peak_allocated", "peak_reserved")
            ] == [10, 15, 20, 30]
    events = bench.events
    assert [x for x in events if type(x) is tuple and x[0] in ("open", "close")] == [
        ("open", "cpu"),
        ("close", "cpu"),
        ("open", "cuda:0"),
        ("close", "cuda:0"),
    ]
    assert events.count("verify_train") == 4 and events.count("record_repeat") == 23
    assert events.count("splits/train.csv") == events.count("images/train.npy") == 4
    assert events.count("publish") == 4 and events[-1] == "finish_run"
    for op, n in (("image_batch", 10), ("texts", 10), ("gallery_build", 3)):
        for phase in ("warmup", "measurement"):
            count = n if phase == "measurement" else (0 if n == 3 else 5)
            for i in range(1, count + 1):
                a = events.index((100, op, phase, i))
                b = events.index((200, op, phase, i))
                assert events[a + 1 : b] == (
                    ["verify_train", "splits/train.csv", "images/train.npy", "publish", "_rename"]
                    if n == 3
                    else []
                )
                if phase == "measurement":
                    assert events[b + 1] == "record_repeat"
    _verify_child(bench, result)
    with observe_pilot(bench.root) as trace:
        other = plan(bench, trace, environment=bench.args["environment"] | dict(power="other"))
        with pytest.raises(runs.ReportError, match="независимый план"):
            pilot.verify_pilot(other, result)
        original = plan(bench, trace)
        bad = replace(result, vectors_sha256=("0" * 64, *result.vectors_sha256[1:]))
        with pytest.raises(runs.ReportError, match="строки"):
            pilot.verify_pilot(original, bad)


def _verify_child(bench, result):
    # Наблюдатель B2 устанавливается до первой строки проекта и остаётся до atexit.
    from datasets.test_pilot_isolation import CHILD, events

    bootstrap = CHILD.read_text(encoding="utf-8").split("def run():")[0]
    code = (
        bootstrap
        + """
sys.addaudithook(audit)
emit("start",None)
import atexit
atexit.register(emit,"end",None)
import json
from pathlib import Path
params=json.load(sys.stdin)
sys.path.extend(params["paths"])
from clip_lab.experiments.pilot_access import observe_pilot
with observe_pilot(Path.cwd()) as trace:
    from clip_lab.datasets import pilot_input as gate
    from clip_lab.experiments import pilot,pilot_plan
    gate._ROOT=Path.cwd()
    gate._COUNT=130
    gate._SHAPE=(2,3,3)
    pilot_plan.PROFILE=params["pin"]
    config=pilot.PilotConfig(trace,**params["args"])
    plan=pilot.plan_pilot(config)
    ref=pilot.RunRef(**params["ref"])
    checked=pilot.verify_pilot(plan,ref)
    assert len(checked.refs)==4
    assert not any(k in sys.modules for k in ("torch","transformers","clip_lab.clip_encoder"))
    emit("origins",None)
    emit("result",checked.run_id)
"""
    )
    params = dict(
        paths=[str(ROOT), str(ROOT / ".venv/Lib/site-packages")],
        pin=PIN,
        args=bench.args,
        ref=asdict(result),
    )
    child = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code],
        cwd=bench.root,
        input=json.dumps(params),
        text=True,
        capture_output=True,
    )
    assert child.returncode == 0, child.stderr
    entries = events(child.stdout)
    assert not any(kind == "forbidden" for _, kind, _ in entries)
    opened = [Path(path) for _, kind, path in entries if kind == "open" and isinstance(path, str)]
    assert not any(
        path.name in ("datasets.lock.json", "train.csv", "train.npy", "classes.csv")
        for path in opened
    )
    assert opened.count(bench.root / PROFILE) == 2


def test_controls():
    images = pilot_checks.controls()
    assert np.array_equal(images[0].image, np.asarray(check_clip.circle()))
    assert [t for _, t in pilot_plan.CONTROLS] == check_clip.TEXTS
    assert tuple(s.sample_id for s in images[1:]) == pilot_plan.COPIES
    for i, size in enumerate((32, 64, 224)):
        a, b = images[1 + i * 2 : 3 + i * 2]
        assert a.image.shape == (size, size, 3) and np.array_equal(a.image, b.image)
        assert not np.shares_memory(a.image, b.image)


def read_failure(case, exc):
    ref = exc.value.run_ref
    doc = json.loads((case.root / "data/runs" / ref.run_id / "report.json").read_bytes())
    assert doc["status"] == ref.status and doc["error"]["code"] == ref.code
    return doc


@pytest.mark.parametrize("fault", ["profile", "rgb", "copy", "id", "interrupt"])
def test_preflight(bench, monkeypatch, fault):
    with observe_pilot(bench.root) as trace:
        p = plan(bench, trace)
        if fault == "profile":
            (bench.root / PROFILE).write_bytes(b"{")
        elif fault == "rgb":
            p = plan(bench, trace, rgb_sha256=("0" * 64, *bench.args["rgb_sha256"][1:]))
        elif fault == "copy":
            original = pilot.verify_train
            monkeypatch.setattr(pilot, "verify_train", lambda m: replace(original(m)))
        elif fault == "id":
            old = pilot.iter_images

            def swap(*args, **kwargs):
                for i, sample in enumerate(old(*args, **kwargs)):
                    yield replace(sample, sample_id="0" * 64) if i == 1 else sample

            monkeypatch.setattr(pilot, "iter_images", swap)
        else:
            monkeypatch.setattr(pilot, "verify_train", Mock(side_effect=KeyboardInterrupt))
        with pytest.raises((DatasetError, KeyboardInterrupt)) as exc:
            pilot.run_pilot(p)
        doc = read_failure(bench, exc)
        assert doc["phase"] == "preflight" and not doc["repeats"] and not doc["checks"]
        assert doc["error"]["code"] == {"interrupt": 130, "profile": 2}.get(fault, 3)
        assert doc["status"] == ("interrupted" if fault == "interrupt" else "failed")
        assert not any(isinstance(e, tuple) for e in bench.events)
    assert len(list((bench.root / "data/runs").iterdir())) == 1


@pytest.mark.parametrize("fault", ["pixel_values", "input_ids", "attention_mask"])
def test_tensor_substitution(bench, monkeypatch, fault):
    original = pilot_checks.Inputs.verify

    def change(self, images, texts, tensors, *, learn):
        if not learn and fault in tensors:
            tensors[fault] = tensors[fault].clone()
            tensors[fault].flatten()[-1] += 1
        return original(self, images, texts, tensors, learn=learn)

    monkeypatch.setattr(pilot_checks.Inputs, "verify", change)
    with observe_pilot(bench.root) as trace, pytest.raises(ValueError, match=fault) as exc:
        pilot.run_pilot(plan(bench, trace))
    assert not read_failure(bench, exc)["repeats"]
    assert bench.events.count(("close", "cpu")) == 1


@pytest.mark.parametrize("fault", ["missing", "rank", "both"])
def test_strict_checkpoint(bench, monkeypatch, fault):
    calculate = pilot_checks.Diagnostics.evaluate

    def inject(self, session, device, train):
        calculate(self, session, device, train)
        if device == "cuda":
            name = "copies.cuda.single"
            if fault == "missing":
                del self.results[name]
                return
            spec = json.loads(self.plan.comparisons)[name]
            a = torch.zeros(6, 3, dtype=torch.float64)
            b = a.clone()
            b[0, 0] = 1e-8
            if fault == "both":
                b[-1, -1] = 0.1
            r = pilot_checks.compare_scores(
                a,
                b,
                tuple(spec["images"]),
                tuple(spec["texts"]),
                spec["before"],
                spec["after"],
                atol=1e-4,
            )
            self.results[name].update(r, scores=[a.tolist(), b.tolist()])

    monkeypatch.setattr(pilot_checks.Diagnostics, "evaluate", inject)
    with observe_pilot(bench.root) as trace:
        p = plan(bench, trace)
        if fault == "missing":
            with pytest.raises(runs.ReportError) as error:
                pilot.run_pilot(p)
            doc = read_failure(bench, error)
        else:
            ref = pilot.run_pilot(p)
            assert ref.status == "failed" and ref.code == 5
            doc = json.loads((p.run.root / "runs" / ref.run_id / "report.json").read_bytes())
            assert doc["review_required"] and doc["error"]["reason"] == "rank_mismatch"
            assert ("numeric_mismatch" in doc["error"]["violations"]) == (fault == "both")
            row = doc["checks"]["comparisons"]["copies.cuda.single"]
            assert row["numeric_ok"] == (fault == "rank")
            assert {pair["axis"] for pair in row["inversions"]} == {"image", "text"}
            assert not row["acceptance_eligible"]
        assert not doc["repeats"] and bench.events.count("finish_run") == 1
        assert bench.events.count(("close", "cuda:0")) == 1


@pytest.mark.parametrize("fault", ["oom", "rename", "reread", "short", "late"])
def test_series_failure(bench, monkeypatch, fault):
    if fault == "oom":
        iterate = ClipSession.iter_image_batches

        def fail(self, *args):
            yield next(iterate(self, *args))
            raise torch.OutOfMemoryError()

        monkeypatch.setattr(ClipSession, "iter_image_batches", fail)
    elif fault == "rename":
        rename = storage._rename

        def fail(source, destination):
            rename(source, destination)
            if "images" in destination.parts:
                raise KeyboardInterrupt

        monkeypatch.setattr(storage, "_rename", fail)
    elif fault == "reread":
        monkeypatch.setattr(pilot, "open_verified", Mock(side_effect=runs.ReportError("reread")))
    elif fault == "short":
        series = pilot._Attempt._series

        def skip(self, session, meta, items, op):
            if op != "gallery_build":
                series(self, session, meta, items, op)

        monkeypatch.setattr(pilot._Attempt, "_series", skip)
    else:
        original = runs.record_repeat

        def late(*args, **kwargs):
            result = original(*args, **kwargs)
            try:
                (bench.root / "configs/datasets.lock.json").read_bytes()
            except PermissionError:
                pass
            return result

        monkeypatch.setattr(runs, "record_repeat", late)
    with pytest.raises((Exception, KeyboardInterrupt)) as exc, observe_pilot(bench.root) as trace:
        pilot.run_pilot(plan(bench, trace))
    assert bench.events.count(("close", "cuda:0")) == 1
    if fault == "reread":
        assert str(exc.value) == "reread" and bench.events.count("finish_run") == 1
        return
    doc = read_failure(bench, exc)
    assert doc["summary"] is None
    if fault in ("oom", "rename"):
        assert len(doc["repeats"]) == 21 and doc["repeats"][-1]["status"] == "failed"
        assert doc["repeats"][-1]["encoded_rows"] == (32 if fault == "oom" else 128)
        assert doc["error"]["code"] == (4 if fault == "oom" else 130)
        assert doc["error"]["batch"] == (2 if fault == "oom" else None)
        assert doc["error"]["publication_phase"] == ("write" if fault == "oom" else "rename")
    elif fault == "late":
        assert len(doc["repeats"]) == 1
    else:
        assert len(doc["repeats"]) == 20


@pytest.mark.parametrize(
    "b,pin,total",
    [
        (16, "2415a12d82609f225524014dadf8618aa7704973bc9438ebcdbd92cd4fdad4a0", 1069),
        (8, "5f8528e6c1c4a969173aa8247bd5b56f43c342ab48ec73067d73414055026081", 2137),
        (1, "809933937dde2678bbca98d4d1955c6ba25818eb507b0abe4b4a1660a5e935a9", 17092),
    ],
)
def test_other_test_plans(bench, monkeypatch, b, pin, total):
    # Иная редакция только на границе фикстуры. В рабочем B2 допустимо только 32.
    path = bench.root / PROFILE
    path.write_bytes(encode(json.loads(path.read_bytes()) | dict(batch_size=b)))
    validate = gate._validate_profile
    monkeypatch.setattr(gate, "_validate_profile", lambda p: validate(p | dict(batch_size=32)))
    monkeypatch.setattr(pilot_plan, "PROFILE", pin)
    with observe_pilot(bench.root) as trace:
        p = plan(bench, trace)
        assert p.encoding_batches == total
        result = pilot.run_pilot(p)
        assert result.status == "completed"
        doc = json.loads((p.run.root / "runs" / result.run_id / "report.json").read_bytes())
        assert ("tail_not_applicable" in doc["limitations"]) == (b == 1)
        for key, n in (("ids", 128), ("tail_ids", 127)):
            groups = doc["checks"]["batches"][key]
            assert [len(g) for g in groups] == [b] * (n // b) + ([n % b] if n % b else [])
            assert tuple(k for g in groups for k in g) == bench.ids[:n]


def test_broken_trace(case):
    with pytest.raises(PermissionError), observe_pilot(case.root) as trace:
        p = plan(case, trace)
        trace._events.pop(1)
        pilot.run_pilot(p)
    assert not (case.root / "data/runs").exists()


def test_no_retry_after_double_fault(bench, monkeypatch):
    first = MemoryError()
    monkeypatch.setattr(pilot_checks.Diagnostics, "evaluate", Mock(side_effect=first))
    monkeypatch.setattr(ClipSession, "close", Mock(side_effect=OSError()))
    with observe_pilot(bench.root) as trace, pytest.raises(MemoryError) as exc:
        pilot.run_pilot(plan(bench, trace))
    assert exc.value is first and "OSError" in first.__notes__[0]
    assert read_failure(bench, exc)["error"]["reason"] == "ram"
    assert bench.events.count(("close", "cpu")) == 1


def test_recheck_output_and_parameters(bench, monkeypatch):
    series = pilot._Attempt._series

    def damage(self, session, meta, items, op):
        series(self, session, meta, items, op)
        if op == "gallery_build":
            session._model.logit_scale.add_(1)
            build = self.refs[2]
            directory = (
                self.run.plan.images.root
                / "pilot"
                / self.run.run_id
                / "2/images"
                / build.feature_version
            )
            (directory / "embeddings.npy").write_bytes(b"x")

    monkeypatch.setattr(pilot._Attempt, "_series", damage)
    with observe_pilot(bench.root) as trace, pytest.raises(RuntimeError) as exc:
        pilot.run_pilot(plan(bench, trace))
    doc = read_failure(bench, exc)
    assert doc["error"]["reason"] == "parameter_mismatch"
    assert doc["error"]["outputs"][0]["build"] == 2
    assert len(doc["repeats"]) == 23 and len(doc["files"]) == 12


@pytest.mark.parametrize(
    "relative",
    [
        "configs/datasets.lock.json",
        "data/prepared/manifest.json",
        "data/references/train.csv",
        "data/audit/validation.json",
        "data/classes.csv",
        "data/raw/archive.zip",
        "data/splits/val.csv",
        "data/images/test.npy",
        "outputs/old/report.json",
    ],
)
def test_intercepted_access(case, relative):
    with pytest.raises(PermissionError), observe_pilot(case.root) as trace:
        try:
            (case.root / relative).read_bytes()
        except PermissionError:
            pass
        plan(case, trace)
    assert not (case.root / "data/runs").exists()
    assert relative not in str(trace._events)


def test_different_builds(bench, monkeypatch):
    iterator = ClipSession.iter_image_batches
    builds = iter((1, 2, 3))

    def distinct(self, *args):
        offset = next(builds)
        for batch in iterator(self, *args):
            yield replace(batch, vectors=np.roll(batch.vectors, offset, axis=1))

    monkeypatch.setattr(ClipSession, "iter_image_batches", distinct)
    with observe_pilot(bench.root) as trace:
        ref = pilot.run_pilot(plan(bench, trace))
        assert ref.code == 0 and len(set(ref.vectors_sha256[1:])) == 3


def test_access_after_terminal(bench, monkeypatch):
    confirm = pilot.open_verified

    def forbidden(*args, **kwargs):
        try:
            (bench.root / "data/classes.csv").read_bytes()
        except PermissionError:
            pass
        return confirm(*args, **kwargs)

    monkeypatch.setattr(pilot, "open_verified", forbidden)
    with pytest.raises(PermissionError), observe_pilot(bench.root) as trace:
        pilot.run_pilot(plan(bench, trace))
    assert bench.events.count("finish_run") == 1
