"""Допуск по метаданным B2 и общие с B1 ограничения локальных путей."""

import hashlib
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from weakref import WeakSet

from .base import DatasetError, canonical, fingerprint, require
from .integrity import diagnostic

_OUTPUT = "data/pilot-inputs/bloodmnist-train.json"
_DATASET = "bloodmnist_224"
_DOI = "10.5281/zenodo.10519652"
_CSV = "splits/train.csv"
_NPY = "images/train.npy"


_VERSION = "7266c017c6fb36a9c95bd37298e24b990b70adacfdbc26933468680932a6664a"
_COUNT = 11959
_SHAPE = (224, 224, 3)


def _directory(path: Path, *, allow_missing_leaf: bool = False) -> None:
    for component in (*reversed(path.parents), path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            if allow_missing_leaf and component == path:
                return
            raise
        require(
            stat.S_ISDIR(info.st_mode) and not component.is_junction(),
            f"Недопустимый каталог {component}",
        )


def _regular(path: Path) -> bool:
    _directory(path.parent)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not path.is_junction(),
        f"Недопустимый файл или ссылка {path}",
    )
    return True


_ROOT = Path(__file__).absolute().parents[2]
_CONFIG = "configs/pilot.json"


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class PilotMetadata:
    """Сверены только профиль и выписка. Файлы train ещё не открывались."""

    root: Path
    dataset_id: str
    source_version: str
    prepared_version: str
    split: str
    count: int
    shape: tuple[int, int, int]
    dtype: str
    layout: str
    color: str
    split_sha256: str
    images_sha256: str
    profile: bytes
    profile_sha256: str
    extract_sha256: str
    extract_file_sha256: str
    selection: str
    size: int
    tail_size: int
    ids_sha256: str
    tail_ids_sha256: str

    @property
    def directory(self) -> Path:
        return self.root / "data/prepared" / self.dataset_id / self.prepared_version


# Только экземпляры, выпущенные проверкой в этом процессе. replace создаёт новый.
_issued: WeakSet[PilotMetadata] = WeakSet()


def _check_context(metadata: PilotMetadata) -> None:
    require(
        type(metadata) is PilotMetadata and metadata in _issued and metadata.root == _ROOT,
        "Нет подтверждения метаданных для этого корня",
    )
    for name in (_CONFIG, _OUTPUT, metadata.directory / _CSV, metadata.directory / _NPY):
        path = _ROOT / name
        with diagnostic(path):
            require(_regular(path), f"Нет файла {path}")


class ProfileError(DatasetError):
    """Синтаксис или параметры профиля, независимо от фазы вызывающей стороны."""


def _unique(items: list[tuple[str, object]]) -> dict:
    obj = dict(items)
    require(len(obj) == len(items), "Повтор ключа JSON")
    return obj


def _invalid_number(value: str) -> None:
    raise DatasetError(f"Недопустимое число {value}")


def _snapshot(name: str) -> tuple[bytes, dict]:
    path = _ROOT / name
    with diagnostic(name):
        require(_regular(path), f"Нет файла {name}")
        raw = path.read_bytes()
        try:
            value = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_unique,
                parse_float=_invalid_number,
                parse_constant=_invalid_number,
            )
            require(type(value) is dict, "Ожидается объект JSON")
        except (ValueError, RecursionError) as exc:
            error = ProfileError if name == _CONFIG else DatasetError
            raise error(f"Ошибка JSON — {exc}") from exc
        return raw, value


def _sha(value: object, field: str) -> str:
    require(type(value) is str and bool(re.fullmatch("[0-9a-f]{64}", value)), f"SHA-256 {field}")
    return value


def _profile(pin: str) -> dict:
    _, p = _snapshot(_CONFIG)
    require(fingerprint(p) == _sha(pin, "профиля"), "H профиля")
    for key, path in (("model_config", "configs/model.json"), ("verified_part", _OUTPUT)):
        if key in p:
            require(p[key] == path, "Подмена пути профиля")
    try:
        _validate_profile(p)
    except DatasetError as exc:
        raise ProfileError(str(exc)) from exc
    return p


def _validate_profile(p: dict) -> None:
    require(
        set(p)
        == set(
            "schema_version series protocol model_config compute_request verified_part "
            "verified_part_sha256 dataset_id split selection count tail_count controls seed "
            "ids_sha256 tail_ids_sha256 device compare_cpu batch_size operations ram".split()
        ),
        "Поля профиля",
    )
    require(
        type(p["schema_version"]) is int
        and p["schema_version"] == 1
        and (p["series"], p["protocol"], p["controls"]) == ("E0", "pilot-v1", "e1.2-v1")
        and (p["dataset_id"], p["split"]) == (_DATASET, "train")
        and p["selection"] == "first-by-id"
        and p["seed"] is None
        and (p["count"], p["tail_count"]) == (128, 127),
        "Схема, пути или отбор профиля",
    )
    # Только допустимый формат запроса Э3.2. Конкретную редакцию закрепляет pin.
    compute = p["compute_request"]
    require(
        type(compute) is dict
        and set(compute)
        == {"software_backend", "attention_policy", "precision", "tf32", "autocast"}
        and (compute["software_backend"], compute["attention_policy"], compute["precision"])
        == ("torch", "auto", "fp32")
        and compute["tf32"] is False
        and compute["autocast"] is False
        and p["device"] == "cuda"
        and p["compare_cpu"] is True
        and p["batch_size"] == 32
        and p["operations"] == ["image_batch", "texts", "gallery_build"]
        and p["ram"] == {"method": "windows_working_set", "interval_ms": 10},
        "Запрос профиля",
    )
    for key in ("verified_part_sha256", "ids_sha256", "tail_ids_sha256"):
        _sha(p[key], key)


def verify_pilot_metadata(*, expected_profile_sha256: str) -> PilotMetadata:
    """Проверить два JSON относительно независимого H профиля, без прохода по train."""
    with diagnostic("Метаданные B2"):
        p = _profile(expected_profile_sha256)
        raw, value = _snapshot(_OUTPUT)
        require(raw == canonical(value) + b"\n", "Байты выписки")
        require(fingerprint(value) == p["verified_part_sha256"], "H выписки")
        require(
            set(value)
            == set(
                "schema_version dataset_id source_version prepared_version split count shape "
                "dtype layout color split_sha256 images_sha256".split()
            ),
            "Поля выписки",
        )
        require(
            type(value["schema_version"]) is int
            and value["schema_version"] == 1
            and value["dataset_id"] == p["dataset_id"]
            and value["source_version"] == _DOI
            and value["prepared_version"] == _VERSION
            and value["split"] == p["split"]
            and value["count"] == _COUNT
            and value["shape"] == list(_SHAPE)
            and (value["dtype"], value["layout"], value["color"]) == ("uint8", "HWC", "RGB"),
            "Версия, источник или формат выписки",
        )
        _sha(value["split_sha256"], _CSV)
        _sha(value["images_sha256"], _NPY)
        value.pop("schema_version")
        value["shape"] = tuple(value["shape"])
        metadata = PilotMetadata(
            root=_ROOT,
            **value,
            profile=canonical(p),
            profile_sha256=expected_profile_sha256,
            extract_sha256=p["verified_part_sha256"],
            extract_file_sha256=hashlib.sha256(raw).hexdigest(),
            selection=p["selection"],
            size=p["count"],
            tail_size=p["tail_count"],
            ids_sha256=p["ids_sha256"],
            tail_ids_sha256=p["tail_ids_sha256"],
        )
        _issued.add(metadata)
        return metadata
