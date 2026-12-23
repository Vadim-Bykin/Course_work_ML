"""Фаза A вне E0. Проверка принятой версии Э2 и выпуск сведений только о train."""

import hashlib
import json
import os
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .base import ID_SCHEMA, DatasetError, canonical, fingerprint, require
from .integrity import diagnostic, file_hash
from .storage import _check_review, _checked, _images, _manifest

_BASE = "240264dd47f34a36a027b7b509c6018f5c406d60"
_LOCK = "configs/datasets.lock.json"
_OUTPUT = "data/pilot-inputs/bloodmnist-train.json"
_DATASET = "bloodmnist_224"
_DOI = "10.5281/zenodo.10519652"
_LOCAL = "534bfb674fcfcfecf691aaca942ced2181d3affae9528a645ae51d12e9f3e1a1"
_AUDIT = "1015d36af7ecbfb3295c84d962f2503f9ba21ba823815de10439d373a3add8e0"
_CSV = "splits/train.csv"
_NPY = "images/train.npy"


@dataclass(frozen=True)
class _Pins:
    version: str
    manifest_sha256: str
    count: int
    shape: tuple[int, int, int]
    prefixes: tuple[tuple[int, str], ...]
    lock_hashes: tuple[str, str]


_APPROVED = _Pins(
    "7266c017c6fb36a9c95bd37298e24b990b70adacfdbc26933468680932a6664a",
    "8367f5052293a9f55abe7c13af387ff2c1d58fb1e729b4365ef19a8199c9a6f4",
    11959,
    (224, 224, 3),
    (
        (128, "95dc502631db45043fdd93eca90192339441ac584c68bea402939fd0c45585e4"),
        (127, "0e05d1ba09684c991a7f4ec723a5951989a45d3742ada58844b2fa60c111ae9f"),
    ),
    (
        "0117c4e1f2189a5b387b7b05d164e00f12ced902431664bdd4f57b913db8b780",
        "ccfa1a6fe3c72ea5365ef518de2a6ba734ea2998549be8adcdffe4268e7c423f",
    ),
)


@dataclass(frozen=True)
class TrainReport:
    """Сводка вне выписки. Не содержит полных метаданных или отдельных ID."""

    lock_file_sha256: str
    lock_fingerprint: str
    manifest_sha256: str
    rgb_count: int
    prefixes: dict[int, str]
    extract: dict[str, object]
    size_bytes: int
    extract_fingerprint: str
    file_sha256: str
    created: bool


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


def _git_checks(root: Path) -> None:
    # Не полагаться на HEAD, индекс, autocrlf или на содержимое рабочей копии.
    try:
        lf = subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "blob", f"{_BASE}:{_LOCK}"], cwd=root
        )
        subprocess.run(["git", "check-ignore", "-q", "--", _OUTPUT], cwd=root, check=True)
    except subprocess.CalledProcessError as exc:
        raise DatasetError("Не подтверждены ревизия lock или игнорирование выписки") from exc
    crlf = lf.replace(b"\n", b"\r\n")
    require(
        (hashlib.sha256(lf).hexdigest(), hashlib.sha256(crlf).hexdigest()) == _APPROVED.lock_hashes,
        "Ожидаемые SHA-256 lock не совпали с принятой ревизией",
    )


def _metadata(directory: Path, lock: dict, pins: _Pins) -> tuple[dict, str]:
    manifest_sha = file_hash(directory / "manifest.json")
    require(manifest_sha == pins.manifest_sha256, "SHA-256 паспорта")
    manifest = _manifest(directory)
    source = lock["sources"][_DATASET]
    prepared = lock["prepared"][_DATASET]
    require(
        type(lock["schema_version"]) is int
        and lock["schema_version"] == 1
        and type(manifest["schema_version"]) is int
        and manifest["dataset_id"] == _DATASET
        and manifest["source"] == source
        and source["version"] == _DOI
        and manifest["local_sha256"] == prepared["local_sha256"] == _LOCAL
        and manifest["prepared_version"] == prepared["prepared_version"] == pins.version
        and manifest["partition"] == prepared["partition"] == {"method": "official"}
        and canonical(manifest["shape"]) == canonical(pins.shape)
        and type(manifest["counts"]["train"]) is int
        and manifest["counts"]["train"] == pins.count,
        "Несовместимая версия, источник или формат BloodMNIST train",
    )
    require(
        manifest["audit"]["review_required"] is True
        and manifest["artifacts"]["audit/validation.json"]
        == prepared["artifacts"]["audit/validation.json"]
        == _AUDIT,
        "Не подтверждён аудит BloodMNIST",
    )
    _check_review(manifest, lock["audit_reviews"])
    for name in (_CSV, _NPY):
        require(manifest["artifacts"][name] == prepared["artifacts"][name], f"Сумма {name} в lock")
    return manifest, manifest_sha


def _verify_train(directory: Path, manifest: dict, pins: _Pins) -> tuple[int, dict[int, str]]:
    # Не разбирать заголовок NPY до проверки файла. CSV проверяет сам _images.
    _checked(directory, manifest, _NPY)
    expected = sorted(
        fingerprint([ID_SCHEMA, _DATASET, _DOI, "train_images", i]) for i in range(pins.count)
    )
    digests: dict[str, str] = {}
    # Исчерпать поток, включая итоговую проверку числа строк и SHA-256 NPY.
    # Равенство вычисленным хешам проверяет и полный строчный hex обоих полей.
    for i, sample in enumerate(_images(directory, manifest, "train", digests=digests)):
        require(sample.sample_id == expected[i], f"Неверный ID train #{i}")
    ids = list(digests)
    require(len(ids) == pins.count, "Неполная проверка RGB train")
    prefixes = {n: fingerprint(ids[:n]) for n, _ in pins.prefixes}
    require(prefixes == dict(pins.prefixes), "Контрольные H префиксов train")
    return len(ids), prefixes


def _publish(target: Path, payload: bytes) -> tuple[bool, str]:
    _directory(target.parent, allow_missing_leaf=True)
    target.parent.mkdir(exist_ok=True)
    created = False
    if not _regular(target):
        stream = NamedTemporaryFile(dir=target.parent, delete=False)
        temp = Path(stream.name)
        try:
            with stream:
                stream.write(payload)
            require(_regular(temp) and temp.read_bytes() == payload, "Временная выписка")
            try:
                if os.name == "nt":
                    temp.rename(target)  # Windows отказывает при существующей цели.
                else:
                    os.link(temp, target)
                created = True
            except FileExistsError:
                pass  # Другой процесс успел первым. Обязательна сверка ниже.
        finally:
            if not created or os.name != "nt":
                temp.unlink(missing_ok=True)
    require(_regular(target), "Нет выписки после публикации")
    actual = target.read_bytes()
    require(actual == payload, "Существующая выписка отличается")
    return created, hashlib.sha256(actual).hexdigest()


def _phase_a(root: Path, pins: _Pins) -> TrainReport:
    directory = root / "data/prepared" / _DATASET / pins.version
    target = root / _OUTPUT
    for path in (root / _LOCK, directory / "manifest.json", directory / _CSV, directory / _NPY):
        require(_regular(path), f"Нет файла {path}")
    raw = (root / _LOCK).read_bytes()
    lock_sha = hashlib.sha256(raw).hexdigest()
    require(lock_sha in pins.lock_hashes, "SHA-256 рабочего lock")
    lock = json.loads(raw)
    manifest, manifest_sha = _metadata(directory, lock, pins)
    count, prefixes = _verify_train(directory, manifest, pins)
    extract = {
        "schema_version": 1,
        "dataset_id": _DATASET,
        "source_version": manifest["source"]["version"],
        "prepared_version": manifest["prepared_version"],
        "split": "train",
        "count": count,
        "shape": manifest["shape"],
        "dtype": manifest["dtype"],
        "layout": manifest["layout"],
        "color": manifest["color"],
        "split_sha256": manifest["artifacts"][_CSV],
        "images_sha256": manifest["artifacts"][_NPY],
    }
    payload = canonical(extract) + b"\n"
    created, file_sha = _publish(target, payload)
    return TrainReport(
        lock_sha,
        fingerprint(lock),
        manifest_sha,
        count,
        prefixes,
        extract,
        len(payload),
        fingerprint(extract),
        file_sha,
        created,
    )


def prepare_bloodmnist_train() -> TrainReport:
    """Проверить train в этом клоне и опубликовать выписку без замещения."""
    root = Path(__file__).absolute().parents[2]
    with diagnostic("Фаза A BloodMNIST"):
        _directory((root / _OUTPUT).parent, allow_missing_leaf=True)
        _git_checks(root)
        return _phase_a(root, _APPROVED)
