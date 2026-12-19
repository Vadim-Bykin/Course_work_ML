"""Независимый план и идентичность версии по P2-06 и P3-06."""

import hashlib
import json
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Literal
from uuid import UUID

from clip_lab.datasets.base import PARTS, canonical, fingerprint

type Scope = Literal["science", "pilot"]
type Modality = Literal["images", "texts"]
type Record = tuple[str, str]

DIM = 512
DTYPE = "<f4"
ROW_BYTES = DIM * 4


def _check(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(f"Недопустимое значение или состав полей {field}")


def _string(value: object) -> bool:
    return (
        type(value) is str
        and bool(value.strip())
        and all(unicodedata.category(c) not in {"Cc", "Cs", "Zl", "Zp"} for c in value)
    )


def _fields(obj: dict, names: str, label: str) -> None:
    _check(type(obj) is dict and obj.keys() == set(names.split()), label)


def _strings(obj: dict, names: str) -> None:
    for name in names.split():
        _check(_string(obj[name]), name)


def _sha(value: str) -> bool:
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_run(run_id: str, build: int) -> None:
    _check(type(run_id) is str, "run_id")
    uid = UUID(run_id)
    _check(uid.version == 4 and str(uid) == run_id, "UUIDv4")
    _check(type(build) is int and build >= 0, "build")


def _domain(scope: Scope, modality: Modality) -> None:
    _check(type(scope) is str and scope in ("science", "pilot"), "scope")
    _check(type(modality) is str and modality in ("texts", "images"), "modality")


def _source(
    scope: Scope, modality: Modality, source: dict, rows: int, split_rows: int | None
) -> None:
    if modality == "texts":
        _fields(source, "list_id list_version", "source")
        _strings(source, "list_id list_version")
        _check(split_rows is None, "split_rows")
        return
    _fields(
        source, "dataset_id prepared_version split selection split_sha256 images_sha256", "source"
    )
    _strings(source, "dataset_id split selection")
    _check(bool(re.fullmatch("[a-z][a-z0-9_]*", source["dataset_id"])), "dataset_id")
    for key in ("prepared_version", "split_sha256", "images_sha256"):
        _check(_sha(source[key]), key)
    if scope == "science":
        _check(source["split"] in PARTS and source["selection"] == "full", "полная часть")
        _check(type(split_rows) is int and rows == split_rows, "число строк полной части")
    else:
        _check(source["split"] == "train" and source["selection"] != "full", "отбор пилота")
        _check(split_rows is None, "split_rows")


def _settings(modality: Modality, data: dict) -> None:
    if modality == "images":
        _fields(data, "format rgb interpolation resize center_crop scale mean std", "settings")
        _strings(data, "format interpolation")
        _check(data["rgb"] is True, "rgb")
        for key in ("resize", "center_crop"):
            _check(type(data[key]) is int and data[key] > 0, key)
        _check(type(data["scale"]) is float and data["scale"] > 0, "scale")
        for key in ("mean", "std"):
            values = data[key]
            _check(
                type(values) is list and len(values) == 3 and all(type(x) is float for x in values),
                key,
            )
        _check(min(data["std"]) > 0, "std")
    else:
        _fields(
            data,
            "tokenization vocab_size lowercase bos_id eos_id pad_id attention_mask "
            "padding_side padding limit truncation",
            "settings",
        )
        _strings(data, "tokenization padding")
        _check(data["padding_side"] in ("left", "right"), "padding_side")
        for key in ("vocab_size", "limit"):
            _check(type(data[key]) is int and data[key] > 0, key)
        for key in ("bos_id", "eos_id", "pad_id"):
            _check(type(data[key]) is int and 0 <= data[key] < data["vocab_size"], key)
        _check(
            type(data["lowercase"]) is bool
            and data["attention_mask"] is True
            and data["truncation"] is False,
            "правила токенизации",
        )


def _recipe(modality: Modality, recipe: dict) -> None:
    _fields(recipe, "model preprocessing compute", "recipe")
    model, prep, compute = (recipe[k] for k in ("model", "preprocessing", "compute"))
    _fields(model, "model_id revision config_sha256 weights_sha256 projection_dim", "model")
    _strings(model, "model_id revision")
    _check(type(model["projection_dim"]) is int and model["projection_dim"] == DIM, "размер")
    _check(_sha(model["config_sha256"]) and _sha(model["weights_sha256"]), "SHA-256 модели")

    _fields(prep, "revision files backend settings libraries", "preprocessing")
    _strings(prep, "revision backend")
    images = modality == "images"
    files = (
        "preprocessor_config.json"
        if images
        else "tokenizer_config.json special_tokens_map.json tokenizer.json"
    )
    _fields(prep["files"], files, "files")
    _check(all(_sha(v) for v in prep["files"].values()), "SHA-256 процессора")
    _settings(modality, prep["settings"])

    _fields(
        compute,
        "encoder_version projection software_backend attention_policy normalization "
        "precision tf32 autocast libraries",
        "compute",
    )
    _strings(compute, "encoder_version projection software_backend attention_policy normalization")
    _check(
        compute["precision"] == "fp32"
        and compute["tf32"] is False
        and compute["autocast"] is False,
        "точность D09",
    )
    for obj, names in (
        (prep, "torchvision pillow" if images else "tokenizers"),
        (compute, "torch transformers numpy safetensors"),
    ):
        _fields(obj["libraries"], names, "libraries")
        _strings(obj["libraries"], names)


@dataclass(frozen=True, slots=True)
class FeaturePlan:
    """Снимок входов до инференса. split_rows берётся из независимого описания части."""

    root: Path
    scope: Scope
    modality: Modality
    records: Sequence[Record]
    source: InitVar[dict]
    recipe: InitVar[dict]
    split_rows: InitVar[int | None] = None
    pinned_version: str | None = None
    ids: tuple[str, ...] = field(init=False)
    compatibility_key: str = field(init=False)
    _metadata: bytes = field(init=False, repr=False)

    def __post_init__(self, source: dict, recipe: dict, split_rows: int | None) -> None:
        _domain(self.scope, self.modality)
        _check(isinstance(self.root, Path) and ".." not in self.root.parts, "корень")
        root = self.root.absolute()
        _check(
            root.is_absolute()
            and not root.drive.startswith("\\\\")
            and all(not part.endswith((" ", ".")) and ":" not in part for part in root.parts[1:]),
            "локальный корень",
        )
        object.__setattr__(self, "root", root)
        _check(self.pinned_version is None or _sha(self.pinned_version), "закреплённая V")
        pairs = []
        for i, record in enumerate(self.records):
            _check(isinstance(record, (tuple, list)) and len(record) == 2, f"строки {i}")
            key, value = record
            valid = _sha if self.modality == "images" else _string
            _check(valid(key) and valid(value), f"входа {i}")
            pairs.append((key, value))
        ids = tuple(key for key, _ in pairs)
        _check(bool(ids) and len(ids) == len(set(ids)), "списка ID")
        object.__setattr__(self, "records", tuple(pairs))
        object.__setattr__(self, "ids", ids)
        _source(self.scope, self.modality, source, len(ids), split_rows)
        _recipe(self.modality, recipe)
        model = fingerprint(recipe["model"])
        prep = fingerprint(recipe["preprocessing"])
        inputs = fingerprint([self.modality, source, pairs])
        key = fingerprint(
            [
                "recipe-v1",
                self.scope,
                self.modality,
                model,
                prep,
                inputs,
                recipe["compute"],
                len(ids),
                DIM,
                DTYPE,
                "C",
            ]
        )
        object.__setattr__(self, "compatibility_key", key)
        metadata = dict(
            schema_version=1,
            scope=self.scope,
            modality=self.modality,
            rows=len(ids),
            dim=DIM,
            dtype=DTYPE,
            order="C",
            source=source,
            recipe=recipe,
            model_fingerprint=model,
            preprocessing_fingerprint=prep,
            input_fingerprint=inputs,
            ids_sha256=fingerprint(ids),
            compatibility_key=key,
        )
        object.__setattr__(self, "_metadata", canonical(metadata))

    @property
    def csv_name(self) -> str:
        return "samples.csv" if self.modality == "images" else "texts.csv"

    def manifest(self, artifacts: dict[str, str]) -> dict:
        _check(
            artifacts.keys() == {"embeddings.npy", self.csv_name}
            and all(_sha(x) for x in artifacts.values()),
            "artifacts",
        )
        content = fingerprint(["content-v1", artifacts])
        return dict(
            json.loads(self._metadata),
            artifacts=artifacts.copy(),
            content_fingerprint=content,
            feature_version=fingerprint(["feature-v1", self.compatibility_key, content]),
        )

    def row_sha256(self, index: int, vector: bytes) -> str:
        _check(type(index) is int and 0 <= index < len(self.ids), "row_index")
        _check(type(vector) is bytes and len(vector) == ROW_BYTES, "байты строки")
        key, value = self.records[index]
        digest = value if self.modality == "images" else fingerprint(value)
        prefix = canonical(["row-v1", self.modality, index, key, digest, DTYPE, DIM])
        return hashlib.sha256(prefix + vector).hexdigest()


@dataclass(frozen=True, slots=True)
class FeatureRef:
    """Закреплённая версия и исходный автор. Сама по себе не даёт допуска."""

    scope: Scope
    modality: Modality
    run_id: str
    build: int
    compatibility_key: str
    content_fingerprint: str
    feature_version: str
    manifest_sha256: str
    run_sha256: str

    def __post_init__(self) -> None:
        _domain(self.scope, self.modality)
        check_run(self.run_id, self.build)
        _check(
            all(
                _sha(v)
                for v in (
                    self.compatibility_key,
                    self.content_fingerprint,
                    self.feature_version,
                    self.manifest_sha256,
                    self.run_sha256,
                )
            ),
            "SHA-256 ссылки",
        )
