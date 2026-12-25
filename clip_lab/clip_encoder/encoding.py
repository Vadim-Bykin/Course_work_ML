"""Потоковое кодирование RGB и текста в одной проверенной сессии."""

import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched
from threading import Lock
from typing import Any, Self

import numpy as np
import torch
from numpy.typing import NDArray

from clip_lab.datasets import ImageSample

from .validation import check_model, check_tensor, normalize, parameter_hash, reject_rows


@dataclass(frozen=True, slots=True)
class TextInput:
    text_id: str
    text: str


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    ids: tuple[str, ...]
    vectors: NDArray[np.float32]


def _valid_string(value: str) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not any(unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in value)
    )


def _rgb(item: ImageSample, row: int) -> NDArray[np.uint8]:
    if not isinstance(item, ImageSample):
        raise ValueError(f"Строка {row}: ожидается ImageSample")
    if not _valid_string(item.sample_id):
        raise ValueError(f"Строка {row}: неверный ID")
    image = item.image
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[-1] != 3
        or min(image.shape) < 1
    ):
        raise ValueError(f"Строка {row}, ID {item.sample_id}: ожидается RGB uint8 HWC")
    return image


def _snapshots(source: Iterable[ImageSample]) -> Iterator[ImageSample]:
    # До следующего next(): даже read-only вид может ссылаться на общий буфер.
    for row, item in enumerate(source, 1):
        image = np.array(_rgb(item, row), copy=True, order="C")
        yield ImageSample(item.sample_id, image)


def _images(processor: Any, items: Sequence[ImageSample], start: int) -> dict[str, torch.Tensor]:
    images = []
    for i, item in enumerate(items, start):
        image = _rgb(item, i)
        if not image.flags.writeable or not image.flags.c_contiguous or min(image.strides) < 0:
            image = image.copy(order="C")
        images.append(image)
    pixels = processor.image_processor(
        images=images, input_data_format="channels_last", return_tensors="pt"
    )["pixel_values"]
    check_tensor(pixels, torch.device("cpu"))
    if pixels.dtype != torch.float32 or pixels.shape != (len(items), 3, 224, 224):
        raise ValueError("Неверные форма или тип pixel_values")
    reject_rows(~torch.isfinite(pixels).flatten(1).all(1), "Неконечные pixel_values")
    return {"pixel_values": pixels}


def _texts(processor: Any, items: Sequence[TextInput], start: int) -> dict[str, torch.Tensor]:
    for i, item in enumerate(items, start):
        if not _valid_string(item.text):
            raise ValueError(f"Строка {i}, ID {item.text_id}: недопустимый текст")
    tok = processor.tokenizer
    encoded = tok(
        [item.text for item in items],
        add_special_tokens=True,
        padding=False,
        truncation=False,
        return_attention_mask=True,
        verbose=False,
    )
    rows = tuple(tuple(row) for row in encoded["input_ids"])
    if len(rows) != len(items):
        raise ValueError("Токенизатор изменил число строк")
    for i, (item, row) in enumerate(zip(items, rows, strict=True), start):
        if not 2 <= len(row) <= 77:
            raise ValueError(f"Строка {i}, ID {item.text_id}: {len(row)} токенов, лимит 77")
        if (
            row[0] != 49406
            or row[-1] != 49407
            or any(type(token) is not int or not 0 <= token < 49408 for token in row)
        ):
            raise ValueError(f"Строка {i}, ID {item.text_id}: неверные токены CLIP")
    width = max(map(len, rows))
    data = tok.pad(encoded, padding="longest", return_tensors="pt")
    tokens, mask = data["input_ids"], data["attention_mask"]
    for tensor in (tokens, mask):
        check_tensor(tensor, torch.device("cpu"))
        if tensor.dtype not in (torch.int32, torch.int64) or tensor.shape != (len(rows), width):
            raise ValueError("Неверная форма или тип input_ids/attention_mask")
    for i, row in enumerate(rows):
        pad = width - len(row)
        if (
            tokens[i].tolist() != [*row, *([49407] * pad)]
            or mask[i].tolist() != [1] * len(row) + [0] * pad
        ):
            raise ValueError(f"Строка {start + i}, ID {items[i].text_id}: ошибка токенов или маски")
    return {"input_ids": tokens, "attention_mask": mask}


class ClipSession:
    """Сессия владеет моделью до close. Успех подтверждается при выходе из with."""

    def __init__(
        self,
        model: torch.nn.Module,
        processor: Any,
        request: str,
        device: torch.device,
        before: str,
    ) -> None:
        self._model = model
        self._processor = processor
        self.request = request
        self.device = device
        self.initial_hash = before
        self.final_hash: str | None = None
        self._lock = Lock()

    def __enter__(self) -> Self:
        if self._model is None:
            raise RuntimeError("Сессия закрыта")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._model is None:
                return
            try:
                self.final_hash = parameter_hash(self._model)
                if self.final_hash != self.initial_hash:
                    raise RuntimeError("Параметры модели изменились")
                check_model(self._model, self.device)
            finally:
                self._model = None
                self._processor = None

    @contextmanager
    def _active(self) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Сессия занята")
        try:
            if self._model is None:
                raise RuntimeError("Сессия закрыта")
            with torch.inference_mode():
                check_model(self._model, self.device)
                yield
        finally:
            self._lock.release()

    def _encode(
        self,
        items: Sequence[ImageSample] | Sequence[TextInput],
        kind: type[ImageSample] | type[TextInput],
        seen: set[str],
        start: int,
        *,
        diagnostic: Any = None,
    ) -> EmbeddingBatch:
        if not isinstance(items, Sequence) or not len(items):
            raise ValueError("Ожидался непустой пакет")
        ids = []
        for i, item in enumerate(items, start):
            if not isinstance(item, kind):
                raise ValueError(f"Строка {i}: ожидается {kind.__name__}")
            key = item.sample_id if isinstance(item, ImageSample) else item.text_id
            if not _valid_string(key) or key in seen:
                raise ValueError(f"Строка {i}: неверный или повторный ID")
            seen.add(key)
            ids.append(key)
        with self._active():
            try:
                if kind is ImageSample:
                    inputs = _images(self._processor, items, start)
                    method = self._model.get_image_features
                else:
                    inputs = _texts(self._processor, items, start)
                    method = self._model.get_text_features
                batch = {k: t.to(self.device) for k, t in inputs.items()}
                for value in batch.values():
                    check_tensor(value, self.device)
                if diagnostic is not None:
                    diagnostic.capture(tuple(ids), batch)
                output = method(**batch, return_dict=True)
                if not hasattr(output, "pooler_output"):
                    raise RuntimeError("Изменился контракт CLIP: нет pooler_output")
                unit = normalize(output.pooler_output, len(ids), self.device)
                if diagnostic is not None:
                    diagnostic.projection(output.pooler_output)
                return EmbeddingBatch(tuple(ids), unit.cpu().contiguous().numpy())
            except Exception as error:
                error.add_note(f"Пакет, строки {start}–{start + len(ids) - 1}")
                raise

    def encode_image(self, item: ImageSample) -> EmbeddingBatch:
        return self.encode_images((item,))

    def encode_images(self, items: Sequence[ImageSample]) -> EmbeddingBatch:
        return self._encode(items, ImageSample, set(), 1)

    def encode_text(self, item: TextInput) -> EmbeddingBatch:
        return self.encode_texts((item,))

    def encode_texts(self, items: Sequence[TextInput]) -> EmbeddingBatch:
        return self._encode(items, TextInput, set(), 1)

    def _iterate(self, source: Iterable, batch_size: int, kind: type) -> Iterator[EmbeddingBatch]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Размер пакета должен быть положительным целым")
        seen: set[str] = set()
        for items in batched(source, batch_size):
            result = self._encode(items, kind, seen, len(seen) + 1)
            del items
            yield result
            del result
        if not seen:
            raise ValueError("Пустой поток")

    def iter_image_batches(
        self, source: Iterable[ImageSample], batch_size: int
    ) -> Iterator[EmbeddingBatch]:
        return self._iterate(_snapshots(source), batch_size, ImageSample)

    def iter_text_batches(
        self, source: Iterable[TextInput], batch_size: int
    ) -> Iterator[EmbeddingBatch]:
        return self._iterate(source, batch_size, TextInput)
