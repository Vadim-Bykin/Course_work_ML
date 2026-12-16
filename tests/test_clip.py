"""Проверки Э1.2. Только тест с меткой clip_integration читает реальные веса."""

import socket
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from scripts import check_clip as clip


def test_missing_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        clip.run("cpu", cache=tmp_path)


def test_wrong_hash(tmp_path: Path) -> None:
    (tmp_path / "model.safetensors").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        clip.verify_files(tmp_path, {"model.safetensors": "0" * 64})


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
        clip.verify_loading(torch.nn.Linear(2, 1), loading_info, tmp_path / "absent.safetensors")


def test_checkpoint_even_with_clean_report(
    tmp_path: Path, loading_info: dict[str, set | list]
) -> None:
    model = torch.nn.Linear(2, 1)
    weights = tmp_path / "tiny.safetensors"
    state = model.state_dict()
    save_file(state, weights)
    clip.verify_loading(model, loading_info, weights)

    save_file({"weight": state["weight"]}, weights)
    with pytest.raises(RuntimeError, match="bias"):
        clip.verify_loading(model, loading_info, weights)

    save_file({**state, "other.position_ids": torch.arange(2)}, weights)
    with pytest.raises(RuntimeError, match=r"other\.position_ids"):
        clip.verify_loading(model, loading_info, weights)

    save_file({**state, "weight": state["weight"] + 1}, weights)
    with pytest.raises(RuntimeError, match="weight"):
        clip.verify_loading(model, loading_info, weights)


def test_unavailable_cuda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA запрошена явно"):
        clip.run("cuda", cache=tmp_path)


def test_fp32_disables_convolution_tf32() -> None:
    clip.configure_fp32(torch)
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
