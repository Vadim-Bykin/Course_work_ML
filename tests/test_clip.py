"""Проверки Э1.2. Только тест с меткой clip_integration читает реальные веса."""

import socket
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from clip_lab.clip_encoder.loader import verify_files, verify_loading
from clip_lab.runtime import configure_fp32
from scripts import check_clip as clip


def test_missing_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        clip.run("cpu", cache=tmp_path)


def test_wrong_hash(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_files(tmp_path, {"model.safetensors": "0" * 64})


@pytest.fixture
def loading_info() -> dict[str, set | list]:
    return {
        "missing_keys": set(),
        "unexpected_keys": set(),
        "mismatched_keys": set(),
        "error_msgs": [],
    }


@pytest.mark.parametrize(
    "field", ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
)
def test_loading_error_stops_before_file_access(
    tmp_path: Path, loading_info: dict[str, set | list], field: str
) -> None:
    loading_info[field] = ["visual_projection.weight"]
    with pytest.raises(RuntimeError, match=field):
        verify_loading(torch.nn.Linear(2, 1), loading_info, tmp_path / "absent.safetensors")


def test_checkpoint_even_with_clean_report(
    tmp_path: Path, loading_info: dict[str, set | list]
) -> None:
    model = torch.nn.Linear(2, 1)
    for i in range(396):
        model.register_parameter(f"tiny{i}", torch.nn.Parameter(torch.zeros(1)))
    for name, length in (("text_model", 77), ("vision_model", 50)):
        tower = torch.nn.Module()
        tower.embeddings = torch.nn.Module()
        tower.embeddings.register_buffer("position_ids", torch.arange(length).unsqueeze(0))
        model.add_module(name, tower)
    weights = tmp_path / "tiny.safetensors"
    state = model.state_dict()
    save_file(state, weights)
    verify_loading(model, loading_info, weights)

    save_file({"weight": state["weight"]}, weights)
    with pytest.raises(RuntimeError, match="bias"):
        verify_loading(model, loading_info, weights)

    save_file({**state, "other.position_ids": torch.arange(2)}, weights)
    with pytest.raises(RuntimeError, match=r"other\.position_ids"):
        verify_loading(model, loading_info, weights)

    save_file({**state, "weight": state["weight"] + 1}, weights)
    with pytest.raises(RuntimeError, match="weight"):
        verify_loading(model, loading_info, weights)

    for replacement in (state["weight"].double(), state["weight"].flatten()):
        save_file({**state, "weight": replacement}, weights)
        with pytest.raises(RuntimeError, match="weight"):
            verify_loading(model, loading_info, weights)
    name = "text_model.embeddings.position_ids"
    save_file({k: v for k, v in state.items() if k != name}, weights)
    with pytest.raises(RuntimeError, match="position_ids"):
        verify_loading(model, loading_info, weights)
    state[name][0, 0] = 1
    save_file(state, weights)
    with pytest.raises(RuntimeError, match="индексы"):
        verify_loading(model, loading_info, weights)
    model.register_buffer("extra", torch.ones(1))
    with pytest.raises(RuntimeError, match="комплект буферов"):
        verify_loading(model, loading_info, weights)


def test_unavailable_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA запрошена явно"):
        clip.run("cuda", cache=tmp_path)


def test_fp32_disables_convolution_tf32() -> None:
    configure_fp32(torch)
    assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.backends.cudnn.conv.fp32_precision == "ieee"


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_invalid_projection(value: float) -> None:
    raw = torch.full((1, 512), value)
    with pytest.raises(ValueError, match="норма проекции"):
        clip.check_embedding(raw, raw, 1)


def test_incorrect_normalization() -> None:
    raw = torch.ones(1, 512)
    with pytest.raises(ValueError, match="L2"):
        clip.check_embedding(raw, raw, 1)


@pytest.mark.clip_integration
def test_offline_clip_cpu_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_network(*args: object, **kwargs: object) -> None:
        pytest.fail("Автономная проверка CLIP попыталась обратиться к сети")

    monkeypatch.setattr(socket, "getaddrinfo", reject_network)
    monkeypatch.setattr(socket.socket, "connect", reject_network)
    clip.run("cuda", compare_cpu=True)


@pytest.mark.parametrize(
    "field", ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
)
def test_missing_report_field(tmp_path: Path, loading_info: dict, field: str) -> None:
    del loading_info[field]
    with pytest.raises(RuntimeError, match=field):
        verify_loading(torch.nn.Linear(1, 1), loading_info, tmp_path / "absent")


def test_cli_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["check_clip.py", "--device", "cpu", "--compare-cpu"])
    assert clip.main() == 1
    with pytest.raises(RuntimeError, match="сравнения"):
        clip.run("cpu", True, cache=tmp_path)


def _inputs() -> dict[str, torch.Tensor]:
    return dict(
        pixel_values=torch.zeros(1, 3, 2, 2),
        input_ids=torch.tensor([[1, 2], [1, 1]]),
        attention_mask=torch.tensor([[1, 1], [1, 0]]),
    )


@pytest.mark.parametrize("field", ["pixel_values", "input_ids", "attention_mask"])
def test_input_change_before_comparison(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    inputs = _inputs()

    def diagnose(request, cache):
        if request == "cuda:0":
            inputs[field].view(-1)[0] += 1
        return torch.zeros(1, 3), clip.InputSnapshot.capture(("i",), ("a", "b"), inputs)

    monkeypatch.setattr(clip, "_diagnose", diagnose)
    monkeypatch.setattr(clip, "resolve_device", lambda *_: "cuda:0")
    with pytest.raises(ValueError, match=field):
        clip.run("cuda", compare_cpu=True)


def test_input_metadata() -> None:
    inputs = _inputs()
    expected = clip.InputSnapshot.capture(("i",), ("a", "b"), inputs)
    with pytest.raises(ValueError, match="ID"):
        expected.verify(clip.InputSnapshot.capture(("i",), ("b", "a"), inputs))
    for value in (inputs["input_ids"].int(), inputs["input_ids"].reshape(2, 1, 2)):
        changed = {**inputs, "input_ids": value}
        with pytest.raises(ValueError, match="input_ids"):
            expected.verify(clip.InputSnapshot.capture(("i",), ("a", "b"), changed))
    del inputs["attention_mask"]
    with pytest.raises(ValueError, match="комплект"):
        clip.InputSnapshot.capture(("i",), ("a", "b"), inputs)
