"""Проверка окружения CLIP Lab без загрузки моделей и данных."""

import argparse
import ctypes
import os
import platform
import sys
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

CACHE = Path(__file__).resolve().parents[1] / ".cache"
PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "Pillow": "PIL.Image",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "medmnist": "medmnist",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "streamlit": "streamlit",
    "pytest": "pytest",
    "ruff": "ruff",
}


def check_medmnist() -> None:
    # MedMNIST 3.0.2 создаёт ~/.medmnist уже при импорте, без обращения к данным.
    key = "USERPROFILE" if os.name == "nt" else "HOME"
    previous = os.environ.get(key)
    try:
        os.environ[key] = str(CACHE)
        from medmnist import BloodMNIST

        if not isinstance(BloodMNIST, type):
            raise RuntimeError("Класс BloodMNIST недоступен")
    finally:
        if previous is None:
            del os.environ[key]
        else:
            os.environ[key] = previous


def check_imports() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
    os.environ.setdefault("HF_HOME", str(CACHE / "huggingface"))
    for package, module in PACKAGES.items():
        try:
            if package == "medmnist":
                check_medmnist()
            else:
                import_module(module)
            print(f"{package} {version(package)}")
        except Exception as exc:
            raise RuntimeError(f"Ошибка импорта {package} ({module}): {exc}") from exc


def select_device(request: str, available: bool) -> str:
    if request not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Неизвестное устройство: {request}")
    if request == "cuda" and not available:
        raise RuntimeError("CUDA запрошена явно, но недоступна. Проверьте драйвер и сборку torch.")
    return "cuda" if available and request != "cpu" else "cpu"


def check_matrix(device: str, batch_size: int) -> None:
    """Проверить весь пакет по точному эталону с целочисленными значениями FP32."""
    import torch

    if batch_size < 1:
        raise ValueError("Размер пакета должен быть положительным")
    left = torch.tensor([[1, 2, 3], [-1, 0, 2]], dtype=torch.float32, device=device)
    right = torch.tensor([[2, 1], [1, 0], [3, -1]], dtype=torch.float32, device=device)
    result = left.repeat(batch_size, 1, 1) @ right.repeat(batch_size, 1, 1)
    if result.is_cuda:
        torch.cuda.synchronize(result.device)
    expected = torch.tensor([[13, -2], [4, -3]], dtype=torch.float32).expand(batch_size, -1, -1)
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    print(f"{result.device} · FP32 · пакет {batch_size} · {result[0].tolist()} · верно")


def runtime_version(torch: ModuleType) -> str:
    """Запросить версию DLL из установленной Windows-сборки."""
    library = Path(torch.__file__).parent / "lib"
    files = list(library.glob("cudart64*.dll"))
    if len(files) != 1:
        raise RuntimeError(f"Ожидалась одна DLL CUDA Runtime в torch/lib, найдено {len(files)}")
    dll = files[0]
    runtime = ctypes.WinDLL(str(dll))
    value = ctypes.c_int()
    status = runtime.cudaRuntimeGetVersion(ctypes.byref(value))
    if status != 0:
        raise RuntimeError(f"cudaRuntimeGetVersion вернул код {status}")
    return f"{value.value // 1000}.{value.value % 1000 // 10}"


def configure_fp32(torch: ModuleType) -> None:
    """Запретить TF32, включая отдельную настройку свёрток CLIP в cuDNN."""
    if os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise RuntimeError("Отключите TORCH_ALLOW_TF32_CUBLAS_OVERRIDE для проверки FP32")
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    matmul = torch.backends.cuda.matmul.fp32_precision
    conv = torch.backends.cudnn.conv.fp32_precision
    if matmul != "ieee" or conv != "ieee":
        raise RuntimeError("Не удалось отключить TF32 для матричных операций и свёрток")
    print(f"FP32 · matmul = {matmul}, cuDNN conv = {conv} (TF32 отключён)")


def diagnose(request: str, batch_size: int) -> None:
    print(f"Python {platform.python_version()} · {platform.platform()} · {platform.machine()}")
    check_imports()
    import torch

    print(f"CUDA сборки PyTorch: {torch.version.cuda or 'CPU-сборка'}")
    if torch.version.cuda and sys.platform == "win32":
        print(f"CUDA Runtime: {runtime_version(torch)}")
    configure_fp32(torch)
    check_matrix("cpu", batch_size)

    available = torch.cuda.is_available()
    print(f"CUDA доступна по данным PyTorch: {'да' if available else 'нет'}")
    print("Архитектуры PyTorch:", ", ".join(torch.cuda.get_arch_list()) or "недоступны")
    count = torch.cuda.device_count()
    print(f"Устройств CUDA: {count}")
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        print(
            f"cuda:{index} · {props.name} · {props.total_memory / 2**20:.0f} МиБ · "
            f"Compute Capability {props.major}.{props.minor}"
        )

    selected = select_device(request, available and count > 0)
    print(f"Выбрано устройство: {selected} (режим {request})")
    if selected == "cuda":
        for index in range(count):
            check_matrix(f"cuda:{index}", batch_size)
    else:
        print("Вычисления на CUDA не проверялись.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32, help="Размер пакета матриц")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Размер пакета должен быть положительным")
    try:
        diagnose(args.device, args.batch_size)
    except Exception as exc:
        print(f"Ошибка диагностики ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
