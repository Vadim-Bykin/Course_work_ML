"""Автономная проверка CLIP ViT-B/32 на одном синтетическом примере."""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from safetensors import safe_open

if __package__:
    from .check_environment import configure_fp32, select_device
else:
    from check_environment import configure_fp32, select_device

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "huggingface"
CONFIG = ROOT / "configs" / "model.json"
TEXTS = [
    "a red circle on a white background",
    "a blue square",
    "a green triangle on a black background",
]
ATOL, RTOL = 1e-4, 1e-3
NORM_TOL, COS_TOL = 1e-5, 1e-6
POSITION_BUFFERS = {
    "text_model.embeddings.position_ids",
    "vision_model.embeddings.position_ids",
}


def verify_files(directory: Path, hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Нет {name} в кэше. См. загрузку в docs/environment.md")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Не совпадает SHA-256 файла {name}. Загрузка модели остановлена.")
    if {p.name for p in directory.iterdir()} != set(hashes):
        raise ValueError("В каталоге ревизии есть непроверенные файлы")


def verify_loading(model: torch.nn.Module, info: dict[str, set | list], weights: Path) -> None:
    """Сверить отчёт Transformers и восстановленные тензоры до переноса на GPU."""
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if field not in info or not isinstance(info[field], (set, list)):
            raise RuntimeError(f"Некорректный отчёт загрузки CLIP, поле {field}")
        if info[field]:
            raise RuntimeError(f"Ошибка загрузки CLIP, {field}: {info[field]}")

    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    with safe_open(weights, framework="pt", device="cpu") as checkpoint:
        keys = set(checkpoint.keys())
        missing = parameters.keys() - keys
        if missing:
            raise RuntimeError(f"В Safetensors отсутствуют параметры: {sorted(missing)}")
        # Transformers скрывает position_ids в отчёте. Проверяем точные имена и значения.
        extra = keys - parameters.keys()
        unknown = extra - (POSITION_BUFFERS & buffers.keys())
        if unknown:
            raise RuntimeError(f"Лишние ключи Safetensors: {sorted(unknown)}")
        for name in sorted(keys):
            actual = parameters[name] if name in parameters else buffers[name]
            expected = checkpoint.get_tensor(name)
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise RuntimeError(
                    f"Тензор {name} не совпадает с Safetensors по типу, форме или данным"
                )
    print(f"Загрузка CLIP без ошибок · сверено параметров: {len(parameters)}")
    print("Сверены служебные буферы:", ", ".join(sorted(extra)) or "нет")


def parameter_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_tensor(tensor: torch.Tensor, device: torch.device) -> None:
    if tensor.device != device:
        raise ValueError(f"Ожидалось устройство {device}, получено {tensor.device}")
    if tensor.is_floating_point() and tensor.dtype != torch.float32:
        raise ValueError(f"Ожидался FP32, получено {tensor.dtype}")


def check_embedding(raw: torch.Tensor, embedding: torch.Tensor, rows: int) -> torch.Tensor:
    if raw.shape != (rows, 512) or embedding.shape != raw.shape:
        raise ValueError(f"Неверные формы проекции и эмбеддинга: {raw.shape}, {embedding.shape}")
    norms = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Нулевая или неконечная норма проекции")
    unit = raw / norms
    error = (torch.linalg.vector_norm(embedding, dim=-1) - 1).abs().max().item()
    if not torch.isfinite(embedding).all() or error > NORM_TOL:
        raise ValueError(f"Ошибка L2-нормы: {error}")
    torch.testing.assert_close(unit, embedding, atol=NORM_TOL, rtol=0)
    print(f"Эмбеддинги {tuple(embedding.shape)}, макс. |норма − 1| = {error:.9g}")
    return unit


@torch.inference_mode()
def forward(
    model: torch.nn.Module, inputs: dict[str, torch.Tensor], device: torch.device
) -> torch.Tensor:
    model.to(device)
    batch = {key: value.to(device) for key, value in inputs.items()}
    for tensor in (*model.parameters(), *model.buffers(), *batch.values()):
        check_tensor(tensor, device)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("CLIP должен быть заморожен в режиме eval")
    print(f"Устройство {device}, вход {batch['pixel_values'].dtype}, inference_mode")
    before = parameter_hash(model)
    output = model(**batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if parameter_hash(model) != before:
        raise RuntimeError("Параметры модели изменились при прямом проходе")
    print(f"SHA-256 параметров до и после совпал: {before}")

    visual = output.vision_model_output.pooler_output
    textual = output.text_model_output.pooler_output
    logits = output.logits_per_image
    for tensor in (visual, textual, output.image_embeds, output.text_embeds, logits):
        check_tensor(tensor, device)
    image = check_embedding(visual, output.image_embeds, 1)
    text = check_embedding(textual, output.text_embeds, 3)
    cosine = image @ text.T
    if not torch.isfinite(cosine).all() or (cosine.abs() > 1 + COS_TOL).any():
        raise ValueError("Некорректное косинусное сходство")
    if logits.shape != (1, 3) or not torch.isfinite(logits).all():
        raise ValueError("Ожидались конечные логиты формы (1, 3)")
    scale = model.logit_scale.exp()
    manual = cosine * scale
    delta = (manual - logits).abs().max().item()
    print(
        f"Логиты {tuple(logits.shape)}, exp(logit_scale) = {scale.item():.9g}, max Δ = {delta:.9g}"
    )
    for description, score, logit in zip(TEXTS, cosine[0], logits[0], strict=True):
        print(f"{description} · cos = {score.item():.10f} · logit = {logit.item():.10f}")
    torch.testing.assert_close(manual, logits, atol=ATOL, rtol=RTOL)
    return cosine.cpu()


def run(request: str, compare_cpu: bool = False, cache: Path = CACHE) -> None:
    selected = select_device(request, request != "cpu" and torch.cuda.is_available())
    if compare_cpu and selected != "cuda":
        raise RuntimeError("Для сравнения CPU и CUDA требуется доступная CUDA")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    revision = config["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Требуется полный SHA ревизии")
    directory = cache / revision
    verify_files(directory, config["sha256"])
    print(f"{config['model_id']} @ {revision} · SHA-256 проверены")

    os.environ["HF_HOME"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import CLIPModel, CLIPProcessor

    configure_fp32(torch)
    if selected == "cuda":
        print(f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(0)}")
    processor = CLIPProcessor.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model, loading_info = CLIPModel.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        ignore_mismatched_sizes=False,
        dtype=torch.float32,
    )
    verify_loading(model, loading_info, directory / "model.safetensors")
    model.eval().requires_grad_(False)
    if (
        model.config.projection_dim != config["projection_dim"]
        or model.config.vision_config.image_size != config["image_size"]
        or model.config.text_config.max_position_embeddings != config["context_length"]
        or processor.tokenizer.model_max_length != config["context_length"]
    ):
        raise ValueError("Параметры модели или процессора не совпадают с configs/model.json")

    image = Image.new("RGB", (320, 256), "white")
    ImageDraw.Draw(image).ellipse((80, 48, 239, 207), fill="red")
    inputs = processor(
        images=image, text=TEXTS, padding=True, truncation=False, return_tensors="pt"
    )
    print("Входы:", {key: tuple(value.shape) for key, value in inputs.items()})
    side = config["image_size"]
    if inputs["pixel_values"].shape != (1, 3, side, side):
        raise ValueError("Неверная форма входного изображения")
    if inputs["input_ids"].shape[1] > model.config.text_config.max_position_embeddings:
        raise ValueError("Текст превышает размер контекста CLIP")
    device = torch.device("cuda:0" if selected == "cuda" else "cpu")
    if compare_cpu:
        reference = forward(model, inputs, torch.device("cpu"))
    result = forward(model, inputs, device)
    if compare_cpu:
        print(f"Макс. |cos CUDA − cos CPU| = {(result - reference).abs().max().item():.10g}")
        torch.testing.assert_close(result, reference, atol=ATOL, rtol=RTOL)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--compare-cpu", action="store_true", help="Сравнить CUDA с CPU")
    args = parser.parse_args()
    try:
        run(args.device, args.compare_cpu)
    except Exception as exc:
        print(f"Ошибка проверки CLIP ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1
    print("Проверка CLIP пройдена")
    return 0


if __name__ == "__main__":
    sys.exit(main())
