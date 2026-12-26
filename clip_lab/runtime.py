"""Выбор устройства и контроль точности без инициализации модели."""

import os
from types import ModuleType


def select_device(request: str, available: bool) -> str:
    if request not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Неизвестное устройство: {request}")
    if request == "cuda" and not available:
        raise RuntimeError("CUDA запрошена явно, но недоступна. Проверьте драйвер и сборку torch.")
    return "cuda" if available and request != "cpu" else "cpu"


def resolve_device(request: str, torch: ModuleType) -> str:
    """Выбрать устройство до загрузки. Явный CPU не требует CUDA."""
    if request == "cpu":
        return request
    mode, sep, index = request.partition(":")
    if mode not in ("auto", "cuda") or (
        sep and (mode != "cuda" or not index.isascii() or not index.isdecimal())
    ):
        raise ValueError(f"Неизвестное устройство: {request}")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if select_device(mode, count > 0) == "cpu":
        return "cpu"
    number = int(index or 0)
    if number >= count:
        raise RuntimeError(f"Нет устройства cuda:{number}, доступно {count}")
    return f"cuda:{number}"


def _check_overrides(torch: ModuleType) -> None:
    if (
        os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
        or os.getenv("NVIDIA_TF32_OVERRIDE") == "1"
    ):
        raise RuntimeError("Отключите внешнее переопределение TF32")
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise RuntimeError("Требуется отключить autocast")


def check_fp32(torch: ModuleType) -> None:
    _check_overrides(torch)
    backends = torch.backends
    if any(
        backend.fp32_precision != "ieee"
        for backend in (backends, backends.cuda.matmul, backends.cudnn, backends.cudnn.conv)
    ):
        raise RuntimeError("Требуется IEEE FP32 без TF32")


def configure_fp32(torch: ModuleType) -> None:
    _check_overrides(torch)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    check_fp32(torch)
