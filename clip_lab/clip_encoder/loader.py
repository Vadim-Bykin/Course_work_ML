"""Восстановление только закреплённого локального CLIP."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors import safe_open

from clip_lab.runtime import configure_fp32, resolve_device

from .encoding import ClipSession
from .validation import check_model, parameter_hash

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "model.json"
FILES = {
    "model.safetensors",
    "config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
}
POSITIONS = {"text_model.embeddings.position_ids": 77, "vision_model.embeddings.position_ids": 50}


@dataclass(frozen=True, slots=True)
class ModelSpec:
    model_id: str
    revision: str
    projection_dim: int
    image_size: int
    context_length: int
    sha256: dict[str, str]

    @classmethod
    def pinned(cls) -> "ModelSpec":
        spec = cls(**json.loads(CONFIG.read_text(encoding="utf-8")))
        if (
            spec.model_id != "openai/clip-vit-base-patch32"
            or not re.fullmatch("[0-9a-f]{40}", spec.revision)
            or (spec.projection_dim, spec.image_size, spec.context_length) != (512, 224, 77)
            or set(spec.sha256) != FILES
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in spec.sha256.values())
        ):
            raise ValueError("Некорректная конфигурация CLIP")
        return spec


def verify_files(directory: Path, hashes: dict[str, str]) -> None:
    if (
        ".." in directory.parts
        or directory.absolute() != directory.resolve()
        or any(p.is_symlink() or p.is_junction() for p in (directory, *directory.parents))
    ):
        raise ValueError("Подмена пути к каталогу ревизии")
    for name, expected in hashes.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Нет {name} в кэше. См. загрузку в docs/environment.md")
        if (
            path.is_symlink()
            or path.resolve().parent != directory.resolve()
            or path.stat().st_nlink != 1
        ):
            raise ValueError(f"Подмена пути {name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Не совпадает SHA-256 файла {name}. Загрузка модели остановлена.")
    if {p.name for p in directory.iterdir()} != set(hashes):
        raise ValueError("В каталоге ревизии есть непроверенные файлы")


def verify_loading(model: torch.nn.Module, info: dict[str, set | list], weights: Path) -> None:
    """Сверить отчёт Transformers и восстановленные тензоры до переноса на GPU."""
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if not isinstance(info, dict) or not isinstance(info.get(field), (set, list)):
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
        unknown = keys - parameters.keys() - POSITIONS.keys()
        if unknown:
            raise RuntimeError(f"Лишние ключи Safetensors: {sorted(unknown)}")
        if buffers.keys() != POSITIONS.keys() or keys - parameters.keys() != POSITIONS.keys():
            raise RuntimeError("Неверный комплект буферов position_ids")
        for name in sorted(keys):
            actual = parameters[name] if name in parameters else buffers[name]
            expected = checkpoint.get_tensor(name)
            if (
                actual.device.type != "cpu"
                or actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or not torch.equal(actual, expected)
            ):
                raise RuntimeError(
                    f"Тензор {name} не совпадает с Safetensors по типу, форме или данным"
                )
            if name in POSITIONS:
                if actual.dtype != torch.long or not torch.equal(
                    actual, torch.arange(POSITIONS[name]).unsqueeze(0)
                ):
                    raise RuntimeError(f"Неверные индексы {name}")
            elif actual.dtype != torch.float32:
                raise RuntimeError(f"Параметр {name} не FP32")
        if len(parameters) != 398:
            raise RuntimeError(f"Ожидалось 398 параметров, получено {len(parameters)}")


def _check_config(spec: ModelSpec, model: Any, processor: Any) -> None:
    from transformers import CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizer
    from transformers.image_utils import SizeDict

    image, tok = processor.image_processor, processor.tokenizer
    config = model.config
    if (
        type(processor) is not CLIPProcessor
        or type(model) is not CLIPModel
        or type(image) is not CLIPImageProcessor
        or type(tok) is not CLIPTokenizer
        or config.projection_dim != spec.projection_dim
        or config.vision_config.image_size != spec.image_size
        or config.text_config.max_position_embeddings != spec.context_length
        or config.text_config.vocab_size != 49408
        or model.visual_projection.out_features != spec.projection_dim
        or model.text_projection.out_features != spec.projection_dim
    ):
        raise ValueError("Неверные классы или размерности CLIP")
    if (
        image.backend != "torchvision"
        or not all(
            (
                image.do_convert_rgb,
                image.do_resize,
                image.do_center_crop,
                image.do_rescale,
                image.do_normalize,
            )
        )
        or image.size != SizeDict(shortest_edge=spec.image_size)
        or image.crop_size != SizeDict(height=spec.image_size, width=spec.image_size)
        or image.resample != Image.Resampling.BICUBIC
        or image.rescale_factor != 1 / 255
        or image.image_mean != (0.48145466, 0.4578275, 0.40821073)
        or image.image_std != (0.26862954, 0.26130258, 0.27577711)
    ):
        raise ValueError("Параметры CLIPImageProcessor не совпадают с Э1.2")
    if (
        tok.model_max_length != spec.context_length
        or tok.vocab_size != 49408
        or (tok.bos_token_id, tok.eos_token_id, tok.pad_token_id) != (49406, 49407, 49407)
        or tok.padding_side != "right"
        or tok.backend_tokenizer.normalizer.normalize_str("ABC") != "abc"
    ):
        raise ValueError("Параметры CLIPTokenizer не совпадают с Э1.2")


def _restore(directory: Path) -> tuple[Any, torch.nn.Module, dict]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    if version("transformers") != "5.27.1":
        raise RuntimeError("Требуется перепроверить контракт pooler_output для Transformers")
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model, info = CLIPModel.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        ignore_mismatched_sizes=False,
        dtype=torch.float32,
    )
    return processor, model, info


def open_encoder(spec: ModelSpec, directory: Path, device: str) -> ClipSession:
    """Открыть сессию для использования в блоке with."""
    target = torch.device(resolve_device(device, torch))
    if spec != ModelSpec.pinned() or directory.name != spec.revision:
        raise ValueError("Ожидались закреплённая конфигурация и полный SHA ревизии")
    verify_files(directory, spec.sha256)
    configure_fp32(torch)
    processor, model, info = _restore(directory)
    try:
        verify_loading(model, info, directory / "model.safetensors")
        _check_config(spec, model, processor)
        model.eval().requires_grad_(False)
        before = parameter_hash(model)
        model.to(target)
        check_model(model, target)
        return ClipSession(model, processor, device, target, before)
    finally:
        del model, processor
