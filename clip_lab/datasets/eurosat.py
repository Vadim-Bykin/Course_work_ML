"""RGB-поставка EuroSAT. Выбор разбиения отделён от декодирования."""

import hashlib
import io
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .base import DatasetSpec, SourceRecord, read_lock, require
from .integrity import diagnostic, zip_members

_CLASSES = (
    ("AnnualCrop", "Annual Crop"),
    ("Forest", "Forest"),
    ("HerbaceousVegetation", "Herbaceous Vegetation"),
    ("Highway", "Highway"),
    ("Industrial", "Industrial"),
    ("Pasture", "Pasture"),
    ("PermanentCrop", "Permanent Crop"),
    ("Residential", "Residential"),
    ("River", "River"),
    ("SeaLake", "Sea Lake"),
)


class EuroSatAdapter:
    spec = DatasetSpec(
        "eurosat_rgb",
        read_lock()["sources"]["eurosat_rgb"],
        (64, 64, 3),
        _CLASSES,
        {"train": 16200, "val": 5400, "test": 5400},
    )

    def iter_records(self, archive: Path) -> Iterator[SourceRecord]:
        categories = {pair[0]: i for i, pair in enumerate(self.spec.classes)}
        with diagnostic(archive), zipfile.ZipFile(archive) as source:
            files = zip_members(
                source, max_count=self.spec.size + 16, max_bytes=256_000_000, max_item=1_048_576
            )
            require(len(files) == self.spec.size, "Неверное количество JPEG")
            seen: set[str] = set()
            labels = {}
            for item in files:
                path = PurePosixPath(item.filename)
                require(path.name.casefold() not in seen, f"Неоднозначное имя JPEG {path.name}")
                seen.add(path.name.casefold())
                category = path.parent.name
                require(
                    category in categories
                    and path.name.startswith(category + "_")
                    and path.suffix == ".jpg",
                    f"Категория или имя JPEG {path}",
                )
                labels[item.filename] = categories[category]
            require(set(labels.values()) == set(categories.values()), "Неполный словарь EuroSAT")
            occurrences: Counter[str] = Counter()
            for item in sorted(files, key=lambda f: f.header_offset):
                with diagnostic(item.filename):
                    data = source.read(item)
                    require(
                        len(data) == item.file_size and data.endswith(b"\xff\xd9"),
                        "Повреждённый JPEG",
                    )
                    with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
                        require(
                            image.mode == "RGB" and image.size == (64, 64),
                            "Ожидался RGB JPEG 64×64",
                        )
                        pixels = np.array(image)
                    digest = hashlib.sha256(data).hexdigest()
                    key = (digest, occurrences[digest])
                    occurrences[digest] += 1
                    yield SourceRecord(key, item.filename, pixels, labels[item.filename])
