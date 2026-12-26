"""Входы D.2 и независимые ожидания. Без импорта CLIP, Torch и опроса устройств."""

import json
from dataclasses import dataclass, field
from weakref import WeakSet

from clip_lab.artifacts.runs import RunPlan
from clip_lab.datasets.base import ID_SCHEMA, canonical, fingerprint, require
from clip_lab.datasets.pilot_input import (
    PilotMetadata,
    ProfileError,
    _snapshot,
    verify_pilot_metadata,
)
from clip_lab.feature_store import FeaturePlan
from clip_lab.feature_store.identity import check_run

from .pilot_access import AccessTrace

PROFILE = "14bbea40896f0472b536a9b398ee30fead5011289849edf96be131c06f0e65b7"
MODEL = "0e2b7672acac4ad50b5b9bbfc7a1462e422b36e5ee306e04d11eacd4625a4e53"
CONTROLS = (
    ("red", "a red circle on a white background"),
    ("blue", "a blue square"),
    ("green", "a green triangle on a black background"),
)
SIZES = (32, 64, 224)
COPIES = tuple(f"circle-{n}-{suffix}" for n in SIZES for suffix in ("b", "a"))


@dataclass(frozen=True)
class PilotConfig:
    """Сведения из внешнего контура исходной попытки. Пути фиксированы."""

    trace: AccessTrace
    code: dict
    environment: dict
    rgb_sha256: tuple[str, ...]
    overrides: dict = field(default_factory=dict)
    retry_of: str | None = None
    root: str = "data"
    profile: str = "configs/pilot.json"


@dataclass(frozen=True, eq=False)
class PilotPlan:
    run: RunPlan
    trace: AccessTrace
    retry_of: str | None
    profile: bytes
    comparisons: bytes

    @property
    def batch_size(self) -> int:
        return json.loads(self.profile)["batch_size"]

    @property
    def encoding_batches(self) -> int:
        b = self.batch_size
        return sum((n + b - 1) // b for n in (11959, 1712, 3421))


_issued: WeakSet[PilotPlan] = WeakSet()


def inputs(trace: AccessTrace) -> tuple[PilotMetadata, dict]:
    start = trace.check()
    meta = verify_pilot_metadata(expected_profile_sha256=PROFILE)
    require(meta.root == trace.root, "Другой корень фазы B")
    _, model = _snapshot("configs/model.json")
    require(fingerprint(model) == MODEL, "H конфигурации модели")
    trace.observed(start, "profile", "verified_part", "model")
    trace.train(meta.directory)
    return meta, model


def _ids(meta: PilotMetadata) -> tuple[str, ...]:
    ids = tuple(
        sorted(
            fingerprint([ID_SCHEMA, meta.dataset_id, meta.source_version, "train_images", i])
            for i in range(meta.count)
        )[: meta.size]
    )
    require(
        len(ids) == 128
        and fingerprint(ids) == meta.ids_sha256
        and fingerprint(ids[:-1]) == meta.tail_ids_sha256,
        "Префиксы Э2",
    )
    return ids


def _recipe(model: dict, request: dict, libraries: dict, images: bool) -> dict:
    def versions(names):
        return {key: libraries[key] for key in names.split()}

    sha = model["sha256"]
    if images:
        files = ["preprocessor_config.json"]
        settings = dict(
            format="uint8-hwc",
            rgb=True,
            interpolation="bicubic",
            resize=224,
            center_crop=224,
            scale=1 / 255,
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        )
    else:
        files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
        settings = dict(
            tokenization="BPE",
            vocab_size=49408,
            lowercase=True,
            bos_id=49406,
            eos_id=49407,
            pad_id=49407,
            attention_mask=True,
            padding_side="right",
            padding="longest",
            limit=77,
            truncation=False,
        )
    return dict(
        model=dict(
            model_id=model["model_id"],
            revision=model["revision"],
            config_sha256=sha["config.json"],
            weights_sha256=sha["model.safetensors"],
            projection_dim=model["projection_dim"],
        ),
        preprocessing=dict(
            revision=model["revision"],
            files={k: sha[k] for k in files},
            backend="torchvision" if images else "tokenizers",
            settings=settings,
            libraries=versions("torchvision pillow" if images else "tokenizers"),
        ),
        compute=dict(
            **request,
            encoder_version="clip-v1",
            projection="projected-pooler",
            normalization="vector-norm-fp32-v1",
            libraries=versions("torch transformers numpy safetensors"),
        ),
    )


def comparisons(ids: tuple[str, ...], b: int) -> dict:
    """Закрытая таблица до наблюдения результатов. Обе оси в порядке эталона."""
    specs = {}
    texts = tuple(k for k, _ in CONTROLS)
    for group, axis in (
        ("original", ("circle",)),
        ("copies", COPIES),
        ("full", ids),
        ("tail", ids[:-1]),
    ):
        size = min(b, len(axis))
        shapes = dict(images=[len(axis), 512], texts=[len(texts), 512])
        raw = {f"raw_{k}": v for k, v in shapes.items()}
        joint_shapes = shapes | raw
        joint_shapes["texts"] = joint_shapes["raw_texts"] = [3 * ((len(axis) + b - 1) // b), 512]
        for device in ("cpu", "cuda"):
            batch = ("batch", device, size)
            for mode in ("single", "joint", "reverse", "common"):
                if mode == "common" and group != "tail":
                    continue
                limits = {} if mode in ("common", "reverse") else dict.fromkeys(shapes, 1e-5)
                diagnostic = list(raw) + [k for k in shapes if k not in limits]
                dimensions = shapes | raw
                if mode == "joint":
                    dimensions = joint_shapes.copy()
                    for k in shapes:
                        key = "normalization_" + k
                        limits[key] = 1e-5
                        dimensions[key] = dimensions[k]
                before = (mode, device, 1 if mode == "single" else size)
                if mode == "common":
                    before = ("full", device, min(b, 128))
                specs[f"{group}.{device}.{mode}"] = dict(
                    images=axis,
                    texts=texts,
                    before=before,
                    after=batch,
                    atol=1e-4,
                    rtol=0,
                    limits=limits,
                    diagnostics=diagnostic,
                    shapes=dimensions,
                )
            for name in ("logits_image", "logits_text"):
                specs[f"{group}.{device}.{name}"] = dict(
                    images=axis,
                    texts=texts,
                    before=(name, device, size),
                    after=("manual_logits", device, size),
                    atol=1e-4,
                    rtol=1e-3,
                    limits={},
                    diagnostics=[],
                    shapes={},
                )
        for mode in ("batch", "single", "joint", "reverse"):
            n = 1 if mode == "single" else size
            specs[f"{group}.devices.{mode}"] = dict(
                images=axis,
                texts=texts,
                before=(mode, "cpu", n),
                after=(mode, "cuda", n),
                atol=1e-4,
                rtol=1e-3,
                limits={},
                diagnostics=list(shapes | raw),
                shapes=joint_shapes if mode == "joint" else shapes | raw,
            )
    return specs


def plan_pilot(config: PilotConfig) -> PilotPlan:
    """Проверить метаданные и собрать ожидания без чтения train и без записи."""
    if type(config) is not PilotConfig or (config.root, config.profile) != (
        "data",
        "configs/pilot.json",
    ):
        raise ProfileError("Ожидались data и configs/pilot.json")
    if type(config.trace) is not AccessTrace:
        raise ProfileError("Нужен наблюдатель фазы B")
    if config.retry_of is not None:
        check_run(config.retry_of, 0)
    meta, model = inputs(config.trace)
    p = json.loads(meta.profile)
    if (
        type(config.overrides) is not dict
        or not config.overrides.keys() <= {"device", "batch_size"}
        or canonical(p | config.overrides) != meta.profile
    ):
        raise ProfileError("Опции не подтверждают утверждённый профиль")
    ids = _ids(meta)
    root = meta.root / "data/features"
    request = p["compute_request"]
    env = config.environment
    if env.get("observed_kernel") is None and env.get("kernel_reason") != "unavailable":
        raise ProfileError("Нужно объяснить отсутствие наблюдения ядра")
    records = tuple(zip(ids, config.rgb_sha256, strict=True))
    images = FeaturePlan(
        root,
        "pilot",
        "images",
        records,
        {
            k: getattr(meta, k)
            for k in (
                "dataset_id",
                "prepared_version",
                "split",
                "selection",
                "split_sha256",
                "images_sha256",
            )
        },
        _recipe(model, request, env["libraries"], True),
    )
    texts = FeaturePlan(
        root,
        "pilot",
        "texts",
        CONTROLS,
        dict(list_id="controls", list_version=p["controls"]),
        _recipe(model, request, env["libraries"], False),
    )
    specs = comparisons(ids, p["batch_size"])
    run = RunPlan(images, texts, p, config.overrides, config.code, env, specs)
    plan = PilotPlan(run, config.trace, config.retry_of, meta.profile, canonical(specs))
    _issued.add(plan)
    return plan


def validate(plan: PilotPlan) -> None:
    if type(plan) is not PilotPlan or plan not in _issued:
        raise ProfileError("Требуется исходный план D.2")
    plan.trace.check()
