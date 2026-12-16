"""Подготовка локальных датасетов без сети и зависимостей от CLIP."""

from .base import DatasetAdapter, DatasetError, DatasetSpec, ImageSample, SourceRecord, read_lock
from .bloodmnist import BloodMnistAdapter
from .cifar10 import Cifar10Adapter
from .eurosat import EuroSatAdapter
from .prepare import prepare_dataset
from .splits import PublishedLists
from .storage import (
    build_lock,
    iter_images,
    load_classes,
    load_provenance,
    load_references,
    validate_dataset,
    verify_lock,
)

__all__ = [
    "BloodMnistAdapter",
    "Cifar10Adapter",
    "DatasetAdapter",
    "DatasetError",
    "DatasetSpec",
    "EuroSatAdapter",
    "ImageSample",
    "PublishedLists",
    "SourceRecord",
    "build_lock",
    "iter_images",
    "load_classes",
    "load_provenance",
    "load_references",
    "prepare_dataset",
    "read_lock",
    "validate_dataset",
    "verify_lock",
]
