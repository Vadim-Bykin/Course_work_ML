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


@pytest.mark.parametrize("readonly", [False, True])
def test_reused_rgb_buffer(session: ClipSession, readonly: bool) -> None:
    buffer = np.empty((2, 4, 3), dtype=np.uint8)
    view = buffer.view()
    view.flags.writeable = not readonly

    def frames():
        for i in range(1, 5):
            buffer.fill(i)
            yield ImageSample(str(i), view)

    stream = session.iter_image_batches(frames(), 3)
    assert next(stream).ids == ("1", "2", "3")
    assert buffer[0, 0, 0] == 3
    assert [row[0] for row in session._model.pixels] == [1, 2, 3]
    assert next(stream).ids == ("4",)
    assert session._model.pixels == [bytes([i]) * buffer.size for i in range(1, 5)]
    assert list(stream) == []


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


@pytest.mark.parametrize(("atol", "ok"), [(None, None), (1.0, True), (0.5, False)])
def test_numeric_gate(atol: float | None, ok: bool | None) -> None:
    scores = torch.tensor([[0.0, 0.5]])
    check = compare_scores(
        scores, scores - 1, ("i",), ("a", "b"), ("single", "cpu", 1), ("batch", "cpu", 2), atol=atol
    )
    assert check["rank_match"] and check["max"] == 1
    assert check["numeric_ok"] is ok
    assert check["acceptance_eligible"] is (ok is True)


def test_auxiliary_delta() -> None:
    values = dict.fromkeys(
        ("image", "text", "visual", "textual", "cosine", "logits"), torch.zeros(1, 1)
    )
    result = _compare(
        values,
        {**values, "visual": torch.ones(1, 1)},
        ("i",),
        ("t",),
        ("single", "cpu", 1),
        ("batch", "cpu", 3),
    )
    assert result["visual"]["numeric_ok"] is None
    assert result["numeric_ok"] and result["acceptance_eligible"]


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


def _verify_batches(
    reference: clip.InputSnapshot, actual: list[clip.InputSnapshot], mode: str, size: int
) -> None:
    """Сверить входы до выравнивания результатов. В каждом пакете своя ширина текста."""
    if mode == "joint":
        (joint,) = actual
        reference.verify(joint)
        return
    step = -1 if mode == "reverse" else 1
    expected = []
    for ids, keys in (
        (reference.images, ("pixel_values",)),
        (reference.texts, ("input_ids", "attention_mask")),
    ):
        order = list(range(len(ids)))[::step]
        for offset in range(0, len(ids), size):
            indices = order[offset : offset + size]
            batch_ids = tuple(ids[i] for i in indices)
            values = {k: reference.tensors[k][indices] for k in keys}
            if "pixel_values" in values:
                expected.append(clip.InputSnapshot(batch_ids, (), values))
            else:
                width = int(values["attention_mask"].sum(1).max())
                expected.append(
                    clip.InputSnapshot(
                        (), batch_ids, {key: t[:, :width] for key, t in values.items()}
                    )
                )
    for left, right in zip(expected, actual, strict=True):
        left.verify(right)


def _verify_devices(cpu: dict, cuda: dict) -> None:
    assert cpu.keys() == cuda.keys()
    for mode in cpu:
        for left, right in zip(cpu[mode], cuda[mode], strict=True):
            left.verify(right)


@pytest.mark.parametrize("key", ["pixel_values", "input_ids", "attention_mask"])
def test_mixed_input_change(key: str) -> None:
    values = {
        "pixel_values": torch.ones(2, 3, 2, 2),
        "input_ids": torch.tensor([[1, 2, 3], [1, 3, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
    }
    reference = clip.InputSnapshot.capture(("r", "c"), ("a", "b"), values)

    def capture():
        return [
            clip.InputSnapshot.capture(
                reference.images, (), {"pixel_values": values["pixel_values"]}
            ),
            clip.InputSnapshot.capture(
                (), reference.texts, {k: v for k, v in values.items() if k != "pixel_values"}
            ),
        ]

    cpu = capture()
    _verify_batches(reference, cpu, "batch", 3)
    values[key].view(-1)[-1] = 0 if key != "attention_mask" else 1
    cuda = capture()
    with pytest.raises(ValueError, match=key):
        _verify_devices({"batch": cpu}, {"batch": cuda})
    with pytest.raises(ValueError, match=key):
        _verify_batches(reference, cuda, "batch", 3)


def _separate(
    session: ClipSession,
    images: list[ImageSample],
    texts: list[TextInput],
    size: int,
    snapshots: list[clip.InputSnapshot],
    monkeypatch: pytest.MonkeyPatch,
) -> dict:
    """Снять реальные входы и проекции раздельных ветвей без повторного вызова."""
    model = session._model
    raw = {"image": [], "text": []}
    ids = tuple(i.sample_id for i in images)
    tids = tuple(t.text_id for t in texts)

    def capture(kind, method):
        def call(**kw):
            assert kw["return_dict"] is True
            start = len(raw[kind]) * size
            span = slice(start, start + size)
            snapshots.append(
                clip.InputSnapshot.capture(
                    ids[span] if kind == "image" else (),
                    tids[span] if kind == "text" else (),
                    {k: v for k, v in kw.items() if k != "return_dict"},
                )
            )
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
        if limit is not None and result[key]["numeric_ok"] is not True:
            result["numeric_ok"] = result["acceptance_eligible"] = False
    result.update(before=before, after=after)
    return result


_COPIES = frozenset({"c", "r"})
_DEVICES = ("cpu", "cuda:0")
_SIZES = {"single": 1, "batch": 3, "joint": 5, "separate": 5, "reverse": 3}
_PAIRS = (
    ("single", "batch"),
    ("joint", "separate"),
    ("batch", "reverse"),
    ("single", "reverse"),
    ("single", "separate"),
)


def _check_fixture(images: list[ImageSample]) -> None:
    rgb = {item.sample_id: item.image for item in images}
    assert len(rgb) == len(images) and _COPIES <= rgb.keys()
    left, right = rgb["c"], rgb["r"]
    assert left.dtype == right.dtype == np.uint8
    assert left.shape == right.shape and left.ndim == 3 and left.shape[-1] == 3
    assert left.tobytes() == right.tobytes(), "Копии RGB различаются"


def _copy_evidence(images: list[ImageSample], traces: dict) -> frozenset[str]:
    """Допуск относится только к этой фикстуре после полной сверки P3-09."""
    _check_fixture(images)
    ids = tuple(item.sample_id for item in images)
    assert set(traces) == set(_DEVICES)
    for modes in traces.values():
        assert modes.keys() == _SIZES.keys()
        for mode, trace in modes.items():
            rows = {}
            for batch in trace:
                if batch.images:
                    for key, row in zip(batch.images, batch.tensors["pixel_values"], strict=True):
                        assert key not in rows
                        rows[key] = row
            assert tuple(rows) == (ids[::-1] if mode == "reverse" else ids)
            assert rows["r"].dtype == rows["c"].dtype == torch.float32
            assert torch.equal(rows["r"], rows["c"]), f"Разные pixel_values копий в {mode}"
    return _COPIES


def _check_plan(checks: list[dict]) -> None:
    """Убедиться в наличии каждого сравнения, включая обе матрицы логитов."""
    expected = []
    for device in _DEVICES:
        for old, new in (("image", "manual"), ("text", "manual"), *_PAIRS):
            expected.append(
                (
                    (old, device, _SIZES.get(old, _SIZES["joint"])),
                    (new, device, _SIZES.get(new, _SIZES["joint"])),
                )
            )
    for mode, size in _SIZES.items():
        expected.append(((mode, "cpu", size), (mode, "cuda:0", size)))
    assert [(c["before"], c["after"]) for c in checks] == expected, "Неполный план I1"


def _scores(runs: dict, descriptor: tuple) -> torch.Tensor:
    mode, device, _ = descriptor
    joint = {"image": "logits", "text": "text_logits", "manual": "manual_logits"}
    if mode in joint:
        return runs[device]["joint"][joint[mode]]
    return runs[device][mode]["cosine"]


def _mixed_decision(
    check: dict,
    left: torch.Tensor,
    right: torch.Tensor,
    ids: tuple,
    tids: tuple,
    evidence: frozenset[str],
) -> dict:
    """Только смешанная синтетическая I1. Строгий отчёт остаётся без изменений."""
    before, after = check["before"], check["after"]
    # Сверяем запись с исходными матрицами, включая все пары, позиции и разрывы.
    logits = after[0] == "manual"
    expected = compare_scores(
        left,
        right,
        ids,
        tids,
        before,
        after,
        atol=ATOL,
        rtol=RTOL if logits or before[1] != after[1] else 0,
    )
    for field in ("max", "at", "rank_match", "has_inversions", "inversions", "ranks"):
        assert check[field] == expected[field], f"Несогласованная диагностика I1: {field}"
    # Независимо от списка инверсий ни один третий кандидат не может сменить место.
    only_copy_positions = True
    for axis, queries, candidates in (("image", ids, tids), ("text", tids, ids)):
        for i, key in enumerate(queries):
            orders = check["ranks"][axis][key]["orders"]
            for j, matrix in enumerate((left, right)):
                row = (matrix if axis == "image" else matrix.T)[i].tolist()
                order = sorted(zip(candidates, row, strict=True), key=lambda p: (-p[1], p[0]))
                assert orders[j] == [x for x, _ in order]
            if orders[0] != orders[1]:
                changed = {a for a, b in zip(*orders, strict=True) if a != b}
                only_copy_positions &= axis == "text" and changed == _COPIES

    numeric = check["numeric_ok"] is True and expected["numeric_ok"] is True
    if not logits and before[1] == after[1]:
        mandatory = ["image", "text"]
        if before[0] == "joint":
            mandatory.append("logits")
        numeric = numeric and all(check[k]["numeric_ok"] is True for k in mandatory)
    strict = check["acceptance_eligible"]
    assert strict is (check["numeric_ok"] is True and check["rank_match"])
    inversions = check["inversions"]
    copies = (
        bool(inversions)
        and only_copy_positions
        and evidence == _COPIES
        and all(
            inv["axis"] == "text" and inv["query"] in tids and frozenset(inv["ids"]) == evidence
            for inv in inversions
        )
    )
    accepted = numeric and (strict or copies)
    reason = "Строгая проверка пройдена" if strict else "Отказ по P3-05"
    if not numeric:
        reason = "Обязательная численная проверка не пройдена"
    elif copies:
        reason = "Только перестановки доказанных RGB-копий в смешанной I1"
    return dict(
        numeric_ok=check["numeric_ok"],
        rank_match=check["rank_match"],
        has_inversions=check["has_inversions"],
        duplicate_only_inversions=copies,
        strict_acceptance_eligible=strict,
        acceptance_eligible=accepted,
        reason=reason,
    )


def _tiny_copies():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    images = [ImageSample(i, rgb.copy()) for i in ("r", "c", "x")]
    traces = {}
    for device in _DEVICES:
        traces[device] = {}
        for mode, size in _SIZES.items():
            items = images[::-1] if mode == "reverse" else images
            batches = []
            for offset in range(0, len(items), size):
                ids = tuple(item.sample_id for item in items[offset : offset + size])
                batches.append(
                    clip.InputSnapshot.capture(
                        ids, (), {"pixel_values": torch.ones(len(ids), 3, 2, 2)}
                    )
                )
            traces[device][mode] = batches
    return images, traces


@pytest.mark.parametrize("fault", ["rgb", "shape", "dtype", "pixel", "missing", "order"])
def test_copy_evidence(fault: str) -> None:
    images, traces = _tiny_copies()
    trace = traces["cuda:0"]
    if fault == "rgb":
        images[0].image[0, 0, 0] = 1
    elif fault == "shape":
        images[0] = ImageSample("r", images[0].image.reshape(1, 4, 3))
    elif fault == "dtype":
        images[0] = ImageSample("r", images[0].image.view(np.int8))
    elif fault == "pixel":
        trace["reverse"][0].tensors["pixel_values"][1, 0, 0, 0] = 0
    elif fault == "missing":
        del trace["joint"]
    else:
        trace["single"].reverse()
    with pytest.raises(AssertionError):
        _copy_evidence(images, traces)


@pytest.mark.parametrize(
    "scenario",
    [
        "copy",
        "exact",
        "ordinary",
        "other",
        "texts",
        "missing",
        "no_threshold",
        "exceeded",
        "tie_order",
        "missing_pair",
        "incomplete",
    ],
)
def test_mixed_policy(scenario: str) -> None:
    images, traces = _tiny_copies()
    evidence = _copy_evidence(images, traces)
    ids, tids = ("r", "c", "x"), ("a", "b")
    left = torch.tensor([[0.5, 0.2], [0.5, 0.2], [0.1, 0.1]])
    right = left.clone()
    right[0, 0] += 1e-6
    atol = ATOL
    if scenario == "copy":
        left[1, 0] += 1e-6
        right[1, 0] -= 1e-6
    if scenario == "ordinary":
        right = left.clone()
    elif scenario == "other":
        left[2, 0] = right[2, 0] = 0.5000005
    elif scenario == "texts":
        right[2, 1] += 1e-6
    elif scenario == "missing":
        evidence = frozenset()
    elif scenario == "no_threshold":
        atol = None
    elif scenario == "exceeded":
        right[0, 0] += 0.01
    before, after = ("image", "cpu", 3), ("manual", "cpu", 3)
    check = compare_scores(left, right, ids, tids, before, after, atol=atol, rtol=RTOL)
    check.update(before=before, after=after)
    if scenario in ("other", "texts"):
        assert any(set(inv["ids"]) == _COPIES for inv in check["inversions"])
        assert any(set(inv["ids"]) != _COPIES for inv in check["inversions"])
    if scenario == "tie_order":
        check["ranks"]["text"]["a"]["orders"][0][:2] = ["r", "c"]
    elif scenario == "missing_pair":
        check["inversions"].clear()
    elif scenario == "incomplete":
        with pytest.raises(AssertionError, match="план"):
            _check_plan([check])
        return
    if scenario in ("tie_order", "missing_pair"):
        with pytest.raises(AssertionError, match="диагностика"):
            _mixed_decision(check, left, right, ids, tids, evidence)
        return
    decision = _mixed_decision(check, left, right, ids, tids, evidence)
    assert decision["acceptance_eligible"] is (scenario in ("copy", "exact", "ordinary"))
    assert decision["strict_acceptance_eligible"] is (scenario == "ordinary")
    assert check["acceptance_eligible"] is (scenario == "ordinary")
    if scenario in ("copy", "exact"):
        assert decision["duplicate_only_inversions"] and decision["has_inversions"]
        assert not decision["rank_match"] and decision["numeric_ok"]
    elif scenario == "ordinary":
        assert not decision["duplicate_only_inversions"]
    elif scenario == "no_threshold":
        assert decision["numeric_ok"] is None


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
    _check_fixture(images)
    sizes = _SIZES
    checks = []
    runs = {}
    traces = {}
    hashes = []
    for device in _DEVICES:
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
                reference = clip.InputSnapshot.capture(ids, tids, inputs)
                trace = {mode: [] for mode in sizes}
                traces[device] = trace
                results = {
                    "joint": clip.forward(
                        session, inputs, ids, tids, checks=checks, snapshots=trace["joint"]
                    )
                }
                _verify_batches(reference, trace["joint"], "joint", sizes["joint"])
                for mode in ("single", "separate", "batch"):
                    results[mode] = _separate(
                        session, images, texts, sizes[mode], trace[mode], patch
                    )
                    _verify_batches(reference, trace[mode], mode, sizes[mode])
                reverse = _separate(
                    session, images[::-1], texts[::-1], sizes["reverse"], trace["reverse"], patch
                )
                _verify_batches(reference, trace["reverse"], "reverse", sizes["reverse"])
                if device == "cuda:0":
                    _verify_devices(traces["cpu"], trace)
                print("Входы проверены", device, {mode: len(v) for mode, v in trace.items()})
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
        for old, new in _PAIRS:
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
    assert hashes[0] and hashes[0] == hashes[1]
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
    _check_plan(checks)
    evidence = _copy_evidence(images, traces)
    decisions = []
    for check in checks:
        before, after = check["before"], check["after"]
        decision = _mixed_decision(
            check, _scores(runs, before), _scores(runs, after), ids, tids, evidence
        )
        decisions.append(decision)
        print("I1", json.dumps(dict(before=before, after=after, **decision), ensure_ascii=False))
    print("Строгий допуск", all(d["strict_acceptance_eligible"] for d in decisions))
    print("Итоговый допуск I1", all(d["acceptance_eligible"] for d in decisions))
    assert all(d["acceptance_eligible"] for d in decisions), "Нарушен допуск P3-05"
