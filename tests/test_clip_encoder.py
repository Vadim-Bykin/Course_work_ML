"""Э3.3.1. Искусственные входы, локальные веса только в I1."""

import hashlib
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from clip_lab import datasets, runtime
from clip_lab.clip_encoder import ClipSession, ModelSpec, TextInput, loader, open_encoder
from clip_lab.clip_encoder.validation import (
    ATOL,
    RTOL,
    align_ids,
    check_cosine,
    compare_scores,
    deviation,
    normalize,
    parameter_hash,
)
from clip_lab.datasets import ImageSample
from scripts import check_clip as clip

CPU = torch.device("cpu")


def test_isolated_import() -> None:
    program = """
import sys
attempts=[]
def guard(event,args):
    if event=="open" and str(args[0]).lower().endswith("datasets.lock.json"):
        attempts.append(args[0])
        raise PermissionError("lock")
sys.addaudithook(guard)
from clip_lab.datasets import ImageSample
from clip_lab.clip_encoder import open_encoder
from scripts import check_environment,check_clip
assert not attempts,attempts
assert "transformers" not in sys.modules
for module in ("cifar10","eurosat","bloodmnist"):
    assert "clip_lab.datasets."+module not in sys.modules
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_public_api() -> None:
    for name in datasets.__all__:
        assert callable(getattr(datasets, name))


@pytest.mark.parametrize("fault", ["revision", "directory", "missing", "extra", "hash", "link"])
def test_before_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    spec = ModelSpec.pinned()
    spec = replace(spec, sha256=dict.fromkeys(spec.sha256, hashlib.sha256(b"x").hexdigest()))
    monkeypatch.setattr(ModelSpec, "pinned", lambda: spec)
    monkeypatch.setattr(loader, "_restore", lambda *_: pytest.fail("Началось восстановление"))
    directory = tmp_path / spec.revision
    directory.mkdir()
    for name in spec.sha256:
        (directory / name).write_bytes(b"x")
    supplied = spec
    path = directory / "tokenizer.json"
    if fault == "revision":
        supplied = replace(spec, revision="a" * 40)
        directory = tmp_path / supplied.revision
    elif fault == "directory":
        directory = tmp_path
    elif fault == "missing":
        path.unlink()
    elif fault == "extra":
        (directory / "other").touch()
    elif fault == "hash":
        path.write_bytes(b"y")
    else:
        # На Windows создание ссылок в изолированной среде может быть запрещено.
        original = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda p: p == path or original(p))
    with pytest.raises(FileNotFoundError if fault == "missing" else ValueError):
        open_encoder(supplied, directory, "cpu")


def test_no_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    spec = ModelSpec.pinned()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="cuda:1"):
        open_encoder(spec, tmp_path, "cuda:1")
    assert runtime.resolve_device("auto", torch) == "cuda:0"
    monkeypatch.setattr(loader, "verify_files", lambda *_: None)
    calls = []

    def fail(directory: Path) -> None:
        calls.append(directory)
        raise torch.OutOfMemoryError()

    monkeypatch.setattr(loader, "_restore", fail)
    with pytest.raises(torch.OutOfMemoryError):
        open_encoder(spec, tmp_path / spec.revision, "auto")
    assert calls == [tmp_path / spec.revision]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert runtime.resolve_device("auto", torch) == "cpu"


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(512), requires_grad=False)
        self.calls = []
        self.pixels = []

    @property
    def tokenizer(self) -> "Tiny":
        return self

    def image_processor(self, images: list, input_data_format: str, return_tensors: str) -> dict:
        assert input_data_format == "channels_last" and return_tensors == "pt"
        assert all(i.flags.c_contiguous and i.flags.writeable for i in images)
        self.pixels.extend(i.tobytes() for i in images)
        return {"pixel_values": torch.ones(len(images), 3, 224, 224)}

    def forward(self, strings: list[str], **options: object) -> dict:
        assert (
            options["add_special_tokens"] and not options["truncation"] and not options["padding"]
        )
        self.strings = strings
        return {"input_ids": [[49406] + [3] * len(s) + [49407] for s in strings]}

    def pad(self, data: dict, padding: str, return_tensors: str) -> dict:
        assert padding == "longest" and return_tensors == "pt"
        rows = data["input_ids"]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([r + [49407] * (width - len(r)) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows]),
        }

    def _output(self, n: int, return_dict: bool) -> SimpleNamespace:
        assert return_dict and torch.is_inference_mode_enabled()
        self.calls.append(n)
        return SimpleNamespace(pooler_output=self.weight.expand(n, -1))

    def get_text_features(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, return_dict: bool
    ) -> SimpleNamespace:
        self.tokens = input_ids
        self.mask = attention_mask
        return self._output(len(input_ids), return_dict)

    def get_image_features(self, pixel_values: torch.Tensor, return_dict: bool) -> SimpleNamespace:
        return self._output(len(pixel_values), return_dict)


@pytest.fixture
def session() -> ClipSession:
    runtime.configure_fp32(torch)
    model = Tiny().eval()
    return ClipSession(model, model, "cpu", CPU, parameter_hash(model))


def test_single_load_and_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    spec = ModelSpec.pinned()
    model = Tiny()
    events = []

    def record(target):
        events.append(target)
        return model

    def restore(directory):
        events.append(directory)
        return model, model, {}

    def fail(**kwargs):
        raise torch.OutOfMemoryError("OOM")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("Опрос CUDA"))
    monkeypatch.setattr(loader, "_restore", restore)
    monkeypatch.setattr(loader, "verify_files", lambda *_: None)
    monkeypatch.setattr(loader, "verify_loading", lambda *_: None)
    monkeypatch.setattr(loader, "_check_config", lambda *_: None)
    monkeypatch.setattr(model, "to", record)
    path = tmp_path / spec.revision
    with pytest.raises(torch.OutOfMemoryError), open_encoder(spec, path, "cpu") as active:
        item = TextInput("one", "x")
        active.encode_text(item)
        active.encode_text(item)
        monkeypatch.setattr(model, "get_text_features", fail)
        active.encode_text(item)
    assert events == [path, CPU]
    assert active._processor is active._model is None
    assert active.final_hash == active.initial_hash


def test_changed_parameter(session: ClipSession) -> None:
    with pytest.raises(RuntimeError, match="изменились"), session:
        session._model.weight[0] = 0
    assert session.final_hash != session.initial_hash
    assert session._model is session._processor is None


def test_modes(session: ClipSession, monkeypatch: pytest.MonkeyPatch) -> None:
    item = TextInput("a", "x")
    with torch.autocast("cpu"), pytest.raises(RuntimeError, match="autocast"):
        session.encode_text(item)
    with monkeypatch.context() as patch:
        patch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
        with pytest.raises(RuntimeError, match="TF32"):
            session.encode_text(item)
    try:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        with pytest.raises(RuntimeError, match="TF32"):
            session.encode_text(item)
    finally:
        runtime.configure_fp32(torch)
    session._model.train()
    with pytest.raises(RuntimeError, match="eval"):
        session.encode_text(item)


@pytest.mark.parametrize("n", [1, 3, 4, 5])
@pytest.mark.parametrize("images", [True, False])
def test_stream(session: ClipSession, n: int, images: bool) -> None:
    model = session._model

    def source():
        for i in range(n):
            assert len(model.calls) == i // 3
            yield (
                ImageSample(str(i), np.zeros((2 + i, 4, 3), np.uint8))
                if images
                else TextInput(str(i), "x")
            )

    with session:
        stream = session.iter_image_batches if images else session.iter_text_batches
        batches = list(stream(source(), 3))
        assert model.calls == ([3, n - 3] if n > 3 else [n])
        assert tuple(i for b in batches for i in b.ids) == tuple(map(str, range(n)))
        for b in batches:
            assert b.vectors.shape == (len(b.ids), 512)
            assert b.vectors.dtype == np.float32 and b.vectors.flags.c_contiguous
            np.testing.assert_allclose(np.linalg.norm(b.vectors, axis=1), 1, atol=1e-5, rtol=0)
    assert session.initial_hash == session.final_hash
    with pytest.raises(RuntimeError, match="закрыта"):
        session.encode_text(TextInput("a", "x"))


def test_stream_errors(session: ClipSession) -> None:
    for stream in (session.iter_image_batches, session.iter_text_batches):
        for size in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="Размер"):
                next(stream([], size))
        with pytest.raises(ValueError, match="Пустой"):
            next(stream([], 2))
    item = TextInput("a", "x")
    stream = session.iter_text_batches([item, TextInput("b", "x"), item], 2)
    assert next(stream).ids == ("a", "b")
    with pytest.raises(ValueError, match="3.*повторный"):
        next(stream)
    for invalid in ("", None, 2, " ", "\ud800"):
        with pytest.raises(ValueError, match="ID"):
            session.encode_text(TextInput(invalid, "x"))
    with pytest.raises(ValueError, match="непустой"):
        session.encode_images([])


def test_memmap(session: ClipSession, tmp_path: Path) -> None:
    array = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    path = tmp_path / "rgb.npy"
    np.save(path, array)
    inputs = [np.load(path, mmap_mode="r"), array[::-1], array[:, ::2], array]
    before = [i.tobytes() for i in inputs]
    batch = session.encode_images([ImageSample(str(i), a) for i, a in enumerate(inputs)])
    assert batch.ids == ("0", "1", "2", "3")
    assert before == session._model.pixels == [i.tobytes() for i in inputs]


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.ones((4, 4, 3)),
        np.zeros((3, 4, 4), np.uint8),
        np.zeros((3, 3), np.uint8),
        np.zeros((2, 2, 1), np.uint8),
        np.zeros((0, 3, 3), np.uint8),
    ],
)
def test_bad_rgb(session: ClipSession, image: object) -> None:
    with pytest.raises(ValueError, match="1.*bad"):
        session.encode_image(ImageSample("bad", image))
    assert not session._model.calls


@pytest.mark.parametrize("s", [None, 1, "", "   ", "\x00", "a\n", "b\tc", "\ud800", "a\u2028b"])
def test_invalid_text(session: ClipSession, s: object) -> None:
    with pytest.raises(ValueError, match="1.*bad"):
        session.encode_text(TextInput("bad", s))
    assert not session._model.calls


def test_token_limit(session: ClipSession, monkeypatch: pytest.MonkeyPatch) -> None:
    model = session._model
    short = TextInput("s", " Ab! ")
    long = TextInput("l", "x" * 75)
    session.encode_texts([short, long])
    assert model.strings == [short.text, long.text]
    assert model.tokens[0, 6:].tolist() == [49407] * 71
    assert model.mask[0].tolist() == [1] * 7 + [0] * 70
    assert model.mask[1].tolist() == [1] * 77
    session.encode_texts([long, short])
    assert model.mask[1].tolist() == [1] * 7 + [0] * 70
    with pytest.raises(ValueError, match="over.*78.*77"):
        session.encode_text(TextInput("over", "x" * 76))
    pad = model.pad

    def corrupt(*args, **kwargs):
        data = pad(*args, **kwargs)
        data["attention_mask"].fill_(1)
        return data

    monkeypatch.setattr(model, "pad", corrupt)
    with pytest.raises(ValueError, match="маски"):
        session.encode_texts([long, short])
    assert model.calls == [2, 2]


@pytest.mark.parametrize(
    "raw",
    [
        torch.ones(2, 512),
        torch.ones(1, 511),
        torch.ones(1, 512).half(),
        torch.ones(1, 512).long(),
        torch.full((1, 512), -torch.inf),
        torch.full((1, 512), 1e38),
    ],
)
def test_projection(raw: torch.Tensor) -> None:
    with pytest.raises(ValueError):
        normalize(raw, 1, CPU)


def test_cosine() -> None:
    check_cosine(torch.tensor([1 + 1e-6], dtype=torch.float64))
    for value in (1.000002, -1.000002, torch.nan, torch.inf):
        with pytest.raises(ValueError):
            check_cosine(torch.tensor([value]))


def test_orders() -> None:
    old = torch.zeros((2, 3), dtype=torch.float64)
    new = old.clone()
    new[0, 0] = 1e-4
    before = ("single", "cpu", 1)
    after = ("batch", "cpu", 2)

    def compare():
        return compare_scores(old, new, ("b", "a"), ("z", "y", "x"), before, after, atol=1e-4)

    check = compare()
    assert check["numeric_ok"] and not check["rank_match"] and check["has_inversions"]
    assert not check["acceptance_eligible"]
    assert check["ranks"]["image"]["b"]["orders"] == [["x", "y", "z"], ["z", "x", "y"]]
    assert len(check["inversions"]) == 3
    assert check["inversions"][-1] == dict(
        axis="text",
        query="z",
        ids=("a", "b"),
        scores=[(0.0, 0.0), (0.0, 1e-4)],
        positions=[(1, 2), (2, 1)],
        gaps=[0.0, 1e-4],
        before=before,
        after=after,
    )
    new[0, 0] = 1.00001e-4
    assert not compare()["numeric_ok"]
    new[0, 0] = 1e-16
    assert compare()["has_inversions"]
    new.zero_()
    assert compare()["acceptance_eligible"]
    assert deviation(new + 1e-5, old, 1e-5)["numeric_ok"]
    assert not deviation(new + 1.00001e-5, old, 1e-5)["numeric_ok"]
    assert deviation(new, old)["numeric_ok"] is None
    with pytest.raises(ValueError):
        compare_scores(old, new, ("a", "a"), ("x", "y", "z"), before, after, atol=1e-4)


def test_common_ids() -> None:
    ids = tuple(map(str, range(128)))
    scores = torch.arange(128).reshape(-1, 1) / 128
    reference = scores[align_ids(ids, ids[:-1], prefix=True)]
    actual = scores[:-1].flip(0)[align_ids(ids[:-1][::-1], ids[:-1])]
    result = compare_scores(
        reference, actual, ids[:-1], ("q",), ("full", "cpu", 32), ("tail", "cpu", 32), atol=1e-4
    )
    assert result["acceptance_eligible"]
    assert result["ranks"]["text"]["q"]["orders"][0] == list(ids[:-1][::-1])
    for bad in (ids[1:], ids[:-2], ids[:-2] + ("0",)):
        with pytest.raises(ValueError):
            align_ids(ids, bad, prefix=True)
    with pytest.raises(ValueError):
        align_ids(ids, ids[1:])


def _separate(
    session: ClipSession,
    images: list[ImageSample],
    texts: list[TextInput],
    size: int,
    reference: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """Снять реальные входы и проекции раздельных ветвей без повторного вызова."""
    model = session._model
    raw = {"image": [], "text": []}
    pixels = []
    tokens = []

    def capture(kind, method):
        def call(**kw):
            assert kw["return_dict"] is True
            if kind == "image":
                pixels.append(kw["pixel_values"].cpu())
            else:
                for row, mask in zip(kw["input_ids"], kw["attention_mask"], strict=True):
                    tokens.append(row[mask.bool()].tolist())
            result = method(**kw)
            raw[kind].append(result.pooler_output.cpu())
            return result

        return call

    with monkeypatch.context() as patch:
        for kind in raw:
            name = f"get_{kind}_features"
            patch.setattr(model, name, capture(kind, getattr(model, name)))
        if size == 1:
            ib = [session.encode_image(item) for item in images]
            tb = [session.encode_text(item) for item in texts]
        else:
            ib = list(session.iter_image_batches(images, size))
            tb = list(session.iter_text_batches(texts, size))
    for batches, expected in (
        (ib, [i.sample_id for i in images]),
        (tb, [t.text_id for t in texts]),
    ):
        assert [i for batch in batches for i in batch.ids] == expected
        assert [len(b.ids) for b in batches] == [
            len(expected[j : j + size]) for j in range(0, len(expected), size)
        ]
    assert torch.equal(torch.cat(pixels), reference["pixel_values"])
    assert tokens == [
        row[mask.bool()].tolist()
        for row, mask in zip(reference["input_ids"], reference["attention_mask"], strict=True)
    ]
    image = torch.from_numpy(np.concatenate([b.vectors for b in ib])).to(session.device)
    text = torch.from_numpy(np.concatenate([b.vectors for b in tb])).to(session.device)
    cosine = image @ text.T
    check_cosine(cosine)
    return dict(
        image=image.cpu(),
        text=text.cpu(),
        visual=torch.cat(raw["image"]),
        textual=torch.cat(raw["text"]),
        cosine=cosine.cpu(),
        logits=(cosine * model.logit_scale.exp()).cpu(),
    )


def _compare(
    left: dict, right: dict, images: tuple, texts: tuple, before: tuple, after: tuple
) -> dict:
    cross = before[1] != after[1]
    result = compare_scores(
        left["cosine"],
        right["cosine"],
        images,
        texts,
        before,
        after,
        atol=ATOL,
        rtol=RTOL if cross else 0,
    )
    for key in ("visual", "textual", "image", "text", "logits"):
        limit = None
        relative = 0
        if not cross:
            if key in ("image", "text"):
                limit = 1e-5
            if key == "logits" and before[0] == "joint":
                limit, relative = ATOL, RTOL
        result[key] = deviation(right[key], left[key], limit, relative)
        if result[key]["numeric_ok"] is False:
            result["numeric_ok"] = result["acceptance_eligible"] = False
    result.update(before=before, after=after)
    return result


@pytest.mark.clip_integration
def test_mixed_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    def forbid(*args, **kwargs):
        pytest.fail("Запрещённое обращение к сети или CUDA")

    monkeypatch.setattr(socket, "getaddrinfo", forbid)
    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(socket.socket, "connect_ex", forbid)
    spec = ModelSpec.pinned()
    red = np.asarray(clip.circle())
    images = [
        ImageSample("r", red),
        ImageSample("b", np.full((48, 64, 3), [0, 0, 255], np.uint8)),
        ImageSample("g", np.full((96, 72, 3), [0, 255, 0], np.uint8)),
        ImageSample("c", red.copy()),
        ImageSample("w", np.full((32, 32, 3), 255, np.uint8)),
    ]
    texts = [TextInput(str(i), s) for i, s in enumerate([*clip.TEXTS, "white"])]
    ids = tuple(i.sample_id for i in images)
    tids = tuple(t.text_id for t in texts)
    sizes = {"single": 1, "batch": 3, "joint": 5, "separate": 5, "reverse": 3}
    checks = []
    runs = {}
    hashes = []
    for device in ("cpu", "cuda:0"):
        with monkeypatch.context() as patch:
            if device == "cpu":
                for name in (
                    "is_available",
                    "device_count",
                    "get_device_properties",
                    "current_device",
                ):
                    patch.setattr(torch.cuda, name, forbid)
            with open_encoder(spec, clip.CACHE / spec.revision, device) as session:
                processor = session._processor
                model = session._model
                inputs = processor(
                    images=[i.image.copy() for i in images],
                    text=[t.text for t in texts],
                    input_data_format="channels_last",
                    padding=True,
                    truncation=False,
                    return_tensors="pt",
                )
                results = {"joint": clip.forward(session, inputs, ids, tids, checks=checks)}
                for mode in ("single", "separate", "batch"):
                    results[mode] = _separate(session, images, texts, sizes[mode], inputs, patch)
                reversed_inputs = {k: v.flip(0) for k, v in inputs.items()}
                reverse = _separate(session, images[::-1], texts[::-1], 3, reversed_inputs, patch)
                ri = align_ids(ids[::-1], ids)
                rt = align_ids(tids[::-1], tids)
                results["reverse"] = {
                    "visual": reverse["visual"][ri],
                    "textual": reverse["textual"][rt],
                    "image": reverse["image"][ri],
                    "text": reverse["text"][rt],
                    "cosine": reverse["cosine"][ri][:, rt],
                    "logits": reverse["logits"][ri][:, rt],
                }
                assert session._model is model and session._processor is processor
                del processor, model
            assert session.initial_hash == session.final_hash
            hashes.append(session.final_hash)
            print("SHA", device, session.initial_hash, session.final_hash)
        runs[device] = results
        for mode, values in results.items():
            print(
                "COPIES",
                device,
                mode,
                *(
                    deviation(values[key][0:1], values[key][3:4])["max"]
                    for key in ("visual", "image")
                ),
            )
            print("SCORES", json.dumps([device, mode, values["cosine"].tolist()]))
        for old, new in (
            ("single", "batch"),
            ("joint", "separate"),
            ("batch", "reverse"),
            ("single", "reverse"),
            ("single", "separate"),
        ):
            checks.append(
                _compare(
                    results[old],
                    results[new],
                    ids,
                    tids,
                    (old, device, sizes[old]),
                    (new, device, sizes[new]),
                )
            )
    assert hashes[0] == hashes[1]
    for mode, size in sizes.items():
        checks.append(
            _compare(
                runs["cpu"][mode],
                runs["cuda:0"][mode],
                ids,
                tids,
                (mode, "cpu", size),
                (mode, "cuda:0", size),
            )
        )
    for check in checks:
        print("CHECK", json.dumps(check))
    failures = [
        (c["before"], c["after"], len(c["inversions"]))
        for c in checks
        if not c["acceptance_eligible"]
    ]
    assert not failures, f"Нарушен допуск или порядок P3-05: {failures}"
