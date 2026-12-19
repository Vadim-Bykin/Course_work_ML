"""Автономная проверка CLIP ViT-B/32 на одном синтетическом примере."""

import argparse
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clip_lab.clip_encoder import ClipSession, ModelSpec, open_encoder
from clip_lab.clip_encoder.validation import (
    ATOL,
    NORM_TOL,
    RTOL,
    check_cosine,
    check_tensor,
    check_unit,
    compare_scores,
    deviation,
    normalize,
)
from clip_lab.runtime import resolve_device

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "huggingface"
TEXTS = [
    "a red circle on a white background",
    "a blue square",
    "a green triangle on a black background",
]


def circle() -> Image.Image:
    image = Image.new("RGB", (320, 256), "white")
    ImageDraw.Draw(image).ellipse((80, 48, 239, 207), fill="red")
    return image


def check_embedding(raw: torch.Tensor, embedding: torch.Tensor, rows: int) -> torch.Tensor:
    unit = normalize(raw, rows, raw.device)
    error = check_unit(embedding, rows, raw.device)
    delta = deviation(unit, embedding, NORM_TOL)
    print(f"Эмбеддинги {tuple(embedding.shape)}, макс. |норма − 1| = {error:.9g}, Δ {delta}")
    torch.testing.assert_close(unit, embedding, atol=NORM_TOL, rtol=0)
    return unit


def forward(
    session: ClipSession,
    inputs: dict[str, torch.Tensor],
    images: tuple[str, ...],
    texts: tuple[str, ...],
    *,
    checks: list[dict],
) -> dict[str, torch.Tensor]:
    """Независимый совместный проход Э1.2 для синтетических входов."""
    with session._active():
        device = session.device
        batch = {key: value.to(device) for key, value in inputs.items()}
        for tensor in batch.values():
            check_tensor(tensor, device)
        output = session._model(**batch, return_dict=True)
        visual = output.vision_model_output.pooler_output
        textual = output.text_model_output.pooler_output
        for tensor in (visual, textual, output.logits_per_image, output.logits_per_text):
            check_tensor(tensor, device)
            if tensor.dtype != torch.float32:
                raise ValueError("Ожидался выход FP32")
        image = check_embedding(visual, output.image_embeds, len(images))
        text = check_embedding(textual, output.text_embeds, len(texts))
        cosine = image @ text.T
        native = output.image_embeds @ output.text_embeds.T
        check_cosine(cosine)
        check_cosine(native)
        scale = session._model.logit_scale.exp()
        manual = cosine * scale
        print(f"Устройство {device}, exp(logit_scale) = {scale.item():.9g}")
        for name, logits in (
            ("image", output.logits_per_image),
            ("text", output.logits_per_text.T),
        ):
            check = compare_scores(
                logits,
                manual,
                images,
                texts,
                (name, str(device), len(images)),
                ("manual", str(device), len(images)),
                atol=ATOL,
                rtol=RTOL,
            )
            check.update(
                before=(name, str(device), len(images)), after=("manual", str(device), len(images))
            )
            checks.append(check)
            print(f"Логиты {name}", check)
        return {
            key: value.cpu()
            for key, value in dict(
                visual=visual,
                textual=textual,
                image=output.image_embeds,
                text=output.text_embeds,
                cosine=native,
                manual=cosine,
                logits=output.logits_per_image,
            ).items()
        }


def _diagnose(request: str, cache: Path) -> torch.Tensor:
    spec = ModelSpec.pinned()
    with open_encoder(spec, cache / spec.revision, request) as session:
        print(f"{spec.model_id} @ {spec.revision} · SHA-256 проверены")
        print("Сверены 398 параметров и оба буфера position_ids")
        if session.device.type == "cuda":
            print(f"CUDA {torch.version.cuda} · {torch.cuda.get_device_name(session.device)}")
        inputs = session._processor(
            images=circle(), text=TEXTS, padding=True, truncation=False, return_tensors="pt"
        )
        print("Входы:", {key: tuple(value.shape) for key, value in inputs.items()})
        if (
            inputs["pixel_values"].shape != (1, 3, 224, 224)
            or inputs["input_ids"].shape != (3, 9)
            or inputs["attention_mask"].sum(1).tolist() != [9, 5, 9]
        ):
            raise ValueError("Неверные входы Э1.2")
        checks = []
        result = forward(session, inputs, ("circle",), tuple(TEXTS), checks=checks)
        if not all(c["acceptance_eligible"] for c in checks):
            raise AssertionError("Расхождение логитов или рангов")
        for description, score, logit in zip(
            TEXTS, result["manual"][0], result["logits"][0], strict=True
        ):
            print(f"{description} · cos = {score.item():.10f} · logit = {logit.item():.10f}")
    print(f"SHA-256 параметров до и после совпал: {session.final_hash}")
    return result["manual"]


def run(request: str, compare_cpu: bool = False, cache: Path = CACHE) -> None:
    target = resolve_device(request, torch) if compare_cpu else request
    if compare_cpu and target == "cpu":
        raise RuntimeError("Для сравнения CPU и CUDA требуется доступная CUDA")
    os.environ["HF_HOME"] = str(cache)
    if compare_cpu:
        reference = _diagnose("cpu", cache)
    result = _diagnose(target, cache)
    if compare_cpu:
        check = compare_scores(
            reference,
            result,
            ("circle",),
            tuple(TEXTS),
            ("joint", "cpu", 1),
            ("joint", target, 1),
            atol=ATOL,
            rtol=RTOL,
        )
        print("Сходства CUDA относительно CPU", check)
        if not check["acceptance_eligible"]:
            raise AssertionError("Различаются сходства или ранги CPU и CUDA")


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
