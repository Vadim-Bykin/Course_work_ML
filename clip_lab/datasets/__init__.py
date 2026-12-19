"""Подготовка локальных датасетов без сети и зависимостей от CLIP."""

from .base import DatasetAdapter, DatasetError, DatasetSpec, ImageSample, SourceRecord, read_lock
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


def __getattr__(name: str) -> type[DatasetAdapter]:
    """Адаптеры читают lock при определении класса. Загружаем их по запросу."""
    if name == "BloodMnistAdapter":
        from .bloodmnist import BloodMnistAdapter

        return BloodMnistAdapter
    if name == "Cifar10Adapter":
        from .cifar10 import Cifar10Adapter

        return Cifar10Adapter
    if name == "EuroSatAdapter":
        from .eurosat import EuroSatAdapter

        return EuroSatAdapter
    raise AttributeError(name)
