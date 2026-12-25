"""Вне таймера. Фактические входы, проекции и обе ориентации логитов CLIP."""

from dataclasses import dataclass, field
from itertools import batched

import torch

from clip_lab.datasets import ImageSample

from .encoding import ClipSession, TextInput, _images, _texts
from .validation import align_ids, check_cosine, check_tensor, check_unit, normalize


@dataclass
class Inputs:
    """Эталон одиночных строк на CPU. Проверка до вызова, до перестановок."""

    pixels: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)

    def verify(self, images: tuple, texts: tuple, tensors: dict, *, learn: bool) -> None:
        keys = ({"pixel_values"} if images else set()) | (
            {"input_ids", "attention_mask"} if texts else set()
        )
        if tensors.keys() != keys or not keys:
            raise ValueError("Комплект входов CLIP")
        if learn and len(images) + len(texts) != 1:
            raise ValueError("Эталон должен быть одиночным")
        for ids in (images, texts):
            if len(set(ids)) != len(ids):
                raise ValueError("Повтор ID")
        copies = {k: v.detach().to("cpu", copy=True) for k, v in tensors.items()}
        if images:
            values = copies["pixel_values"]
            if values.shape != (len(images), 3, 224, 224) or values.dtype != torch.float32:
                raise ValueError("Форма pixel_values")
            for key, row in zip(images, values, strict=True):
                if learn:
                    self.pixels.setdefault(key, row)
                if key not in self.pixels or not torch.equal(row, self.pixels[key]):
                    raise ValueError("Изменился pixel_values")
        if texts:
            tokens, masks = copies["input_ids"], copies["attention_mask"]
            if learn:
                self.tokens.setdefault(texts[0], (tokens[0], masks[0]))
            width = max(len(self.tokens[k][0]) for k in texts)
            for name, rows, index, pad in (
                ("input_ids", tokens, 0, 49407),
                ("attention_mask", masks, 1, 0),
            ):
                if rows.shape != (len(texts), width):
                    raise ValueError("Ширина дополнения CLIP")
                for key, row in zip(texts, rows, strict=True):
                    ref = self.tokens[key][index]
                    if (
                        row.dtype != ref.dtype
                        or not torch.equal(row[: len(ref)], ref)
                        or not (row[len(ref) :] == pad).all()
                    ):
                        raise ValueError(f"Изменился {name}")


@dataclass
class _Capture:
    inputs: Inputs
    expected: tuple
    image: bool
    learn: bool
    raw: torch.Tensor | None = None

    def capture(self, ids: tuple, tensors: dict) -> None:
        if ids != self.expected:
            raise ValueError("ID перед вызовом CLIP")
        self.inputs.verify(
            ids if self.image else (), () if self.image else ids, tensors, learn=self.learn
        )

    def projection(self, raw: torch.Tensor) -> None:
        self.raw = raw.detach().to("cpu", copy=True)


@dataclass
class Pass:
    groups: tuple
    values: dict[str, torch.Tensor]
    scores: torch.Tensor
    logits: dict[str, torch.Tensor] = field(default_factory=dict)
    independent: dict[str, torch.Tensor] = field(default_factory=dict)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    scores = left @ right.T
    check_cosine(scores)
    return scores.cpu()


def separate(
    session: ClipSession,
    images: tuple,
    texts: tuple,
    size: int,
    inputs: Inputs,
    *,
    single: bool = False,
    reverse: bool = False,
    learn: bool = False,
) -> Pass:
    """Вызов того же кодировщика, что и при измерениях, с наблюдением до forward."""
    values = {}
    indexes = {}
    groups = []
    for name, items, kind, n in (
        ("images", images, ImageSample, size),
        ("texts", texts, TextInput, len(texts)),
    ):
        visual = kind is ImageSample
        ids = tuple(x.sample_id if visual else x.text_id for x in items)
        order = ids[::-1] if reverse else ids
        sequence = items[::-1] if reverse else items
        units, raws = [], []
        seen = set()
        actual = ()
        for part in batched(sequence, 1 if single else n):
            start = len(actual)
            expected = order[start : start + len(part)]
            watch = _Capture(inputs, expected, visual, learn)
            result = session._encode(part, kind, seen, start + 1, diagnostic=watch)
            if result.ids != expected or watch.raw is None:
                raise ValueError("Нет подтверждения выхода CLIP")
            if visual:
                groups.append(result.ids)
            actual += result.ids
            units.append(torch.from_numpy(result.vectors))
            raws.append(watch.raw)
        if actual != order:
            raise ValueError("Последовательность ID CLIP")
        indexes[name] = align_ids(actual, ids)
        values[name] = torch.cat(units)
        values["raw_" + name] = torch.cat(raws)
    with session._active():
        scores = _cosine(values["images"].to(session.device), values["texts"].to(session.device))
    for key in values:
        values[key] = values[key][indexes[key.removeprefix("raw_")]]
    return Pass(tuple(groups), values, scores[indexes["images"]][:, indexes["texts"]])


def joint(session: ClipSession, images: tuple, texts: tuple, size: int, inputs: Inputs) -> Pass:
    """Каждый пакет изображений против всех трёх строк в совместном вызове."""
    values = {"images": [], "texts": [], "raw_images": [], "raw_texts": []}
    logits = {"logits_image": [], "logits_text": [], "manual_logits": []}
    independent = {"images": [], "texts": []}
    groups = []
    scores = []
    device = session.device
    with session._active():
        for part in batched(images, size):
            iids = tuple(x.sample_id for x in part)
            tids = tuple(x.text_id for x in texts)
            groups.append(iids)
            batch = _images(session._processor, part, 1) | _texts(session._processor, texts, 1)
            batch = {k: v.to(device) for k, v in batch.items()}
            for tensor in batch.values():
                check_tensor(tensor, device)
            inputs.verify(iids, tids, batch, learn=False)
            out = session._model(**batch, return_dict=True)
            units = {}
            for name, raw, embed, count in (
                ("images", out.vision_model_output.pooler_output, out.image_embeds, len(part)),
                ("texts", out.text_model_output.pooler_output, out.text_embeds, len(texts)),
            ):
                check_unit(embed, count, device)
                units[name] = normalize(raw, count, device)
                independent[name].append(units[name].cpu())
                values[name].append(embed.cpu())
                values["raw_" + name].append(raw.cpu())
            scores.append(_cosine(out.image_embeds, out.text_embeds))
            cosine = units["images"] @ units["texts"].T
            check_cosine(cosine)
            scale = session._model.logit_scale.exp()
            check_tensor(scale, device)
            if scale.ndim or not torch.isfinite(scale) or scale <= 0:
                raise ValueError("Масштаб логитов CLIP")
            for key, matrix in (
                ("logits_image", out.logits_per_image),
                ("logits_text", out.logits_per_text.T),
                ("manual_logits", cosine * scale),
            ):
                check_tensor(matrix, device)
                if (
                    matrix.dtype != torch.float32
                    or matrix.shape != cosine.shape
                    or not torch.isfinite(matrix).all()
                ):
                    raise ValueError("Форма, тип или значения логитов")
                logits[key].append(matrix.cpu())
    return Pass(
        tuple(groups),
        {k: torch.cat(v) for k, v in values.items()},
        torch.cat(scores),
        {k: torch.cat(v) for k, v in logits.items()},
        {k: torch.cat(v) for k, v in independent.items()},
    )
