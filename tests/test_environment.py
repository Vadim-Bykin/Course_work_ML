"""Проверки среды без сети, весов и датасетов."""

import sys
from importlib.metadata import version
from pathlib import Path

import pytest
import torch

from clip_lab.runtime import select_device
from scripts import check_environment as env


def test_isolated_python() -> None:
    assert sys.prefix != sys.base_prefix
    assert sys.version_info[:2] == (3, 12)
    assert Path(torch.__file__).is_relative_to(Path(sys.prefix))


def test_imports() -> None:
    env.check_imports()


def test_installed_versions() -> None:
    assert version("pip") == "26.3.1"
    root = Path(__file__).resolve().parents[1]
    lock = (root / "requirements.lock").read_text(encoding="utf-8").splitlines()
    for line in lock:
        if line and not line.startswith(("#", "-")):
            name, expected = line.split()[0].split("==")
            assert version(name) == expected, name
    assert version("torch") == "2.11.0+cu128"
    assert version("torchvision") == "0.26.0+cu128"
    assert torch.version.cuda == "12.8"


@pytest.mark.parametrize(
    ("request_mode", "available", "expected"),
    [("auto", True, "cuda"), ("auto", False, "cpu"), ("cpu", True, "cpu"), ("cuda", True, "cuda")],
)
def test_device_choice(request_mode: str, available: bool, expected: str) -> None:
    assert select_device(request_mode, available) == expected


def test_explicit_cuda_cannot_fall_back() -> None:
    with pytest.raises(RuntimeError, match="CUDA запрошена явно"):
        select_device("cuda", False)


def test_failed_cuda_operation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeDevice:
        name, total_memory, major, minor = "GPU", 1024, 12, 0

    monkeypatch.setattr(sys, "argv", ["check_environment.py", "--device", "cuda"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_120"])
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: FakeDevice())

    def fail_on_cuda(device: str, batch_size: int) -> None:
        if device.startswith("cuda"):
            raise RuntimeError("Ошибка матричной операции CUDA")

    monkeypatch.setattr(env, "check_matrix", fail_on_cuda)
    assert env.main() == 1
    assert "Ошибка матричной операции CUDA" in capsys.readouterr().err


def test_invalid_batch_size() -> None:
    with pytest.raises(ValueError, match="Размер пакета"):
        env.check_matrix("cpu", 0)


def test_cpu() -> None:
    env.check_matrix("cpu", 1)


def test_wrong_product_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.Tensor, "__matmul__", lambda left, right: torch.zeros((1, 2, 2)))
    with pytest.raises(AssertionError):
        env.check_matrix("cpu", 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Нет доступной CUDA")
def test_cuda() -> None:
    env.check_matrix("cuda:0", 32)


def test_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Явный CPU обратился к CUDA")

    monkeypatch.setattr(env, "runtime_version", forbidden)
    monkeypatch.setattr(env.ctypes, "WinDLL", forbidden, raising=False)
    for name in (
        "is_available",
        "get_arch_list",
        "device_count",
        "get_device_properties",
        "current_device",
        "get_device_name",
        "synchronize",
    ):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    env.diagnose("cpu", 2)
