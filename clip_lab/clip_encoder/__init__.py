"""Локальная сессия CLIP и типы пакетного кодирования."""

from .encoding import ClipSession, EmbeddingBatch, TextInput
from .loader import ModelSpec, open_encoder

__all__ = ["ClipSession", "EmbeddingBatch", "ModelSpec", "TextInput", "open_encoder"]
