"""Проверки до чтения полезной нагрузки. Имена из архивов не используются для записи."""

import csv
import gzip
import hashlib
import re
import stat
import struct
import tarfile
import tempfile
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from PIL import Image

from .base import RGB, DatasetError, canonical, require


def file_hash(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def rgb_hash(image: RGB) -> str:
    digest = hashlib.sha256(canonical(["RGB", "uint8", *image.shape]))
    digest.update(image.tobytes(order="C"))
    return digest.hexdigest()


@contextmanager
def diagnostic(subject: object) -> Iterator[None]:
    try:
        yield
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        EOFError,
        OverflowError,
        SyntaxError,
        struct.error,
        csv.Error,
        Image.DecompressionBombError,
        tarfile.TarError,
        zipfile.BadZipFile,
        zlib.error,
        NotImplementedError,
    ) as exc:
        raise DatasetError(f"{subject} — {exc}") from exc


def check_name(name: str, seen: set[str]) -> None:
    path = name.removesuffix("/")
    parts = path.split("/")
    require(
        bool(path)
        and not re.search(r'[\\:<>"|?*\x00-\x1f]', path)
        and all(
            p and not p.endswith((" ", ".")) and not PureWindowsPath(p).is_reserved() for p in parts
        ),
        f"Недопустимый путь {name!r}",
    )
    require(path.casefold() not in seen, f"Повтор пути {name}")
    seen.add(path.casefold())


def zip_members(
    archive: zipfile.ZipFile, *, max_count: int, max_bytes: int, max_item: int
) -> list[zipfile.ZipInfo]:
    entries = archive.infolist()
    require(0 < len(entries) <= max_count, "Недопустимое число элементов ZIP")
    seen: set[str] = set()
    total = 0
    files = []
    for item in entries:
        name = item.orig_filename
        check_name(name, seen)
        kind = stat.S_IFMT(item.external_attr >> 16)
        expected = stat.S_IFDIR if item.is_dir() else stat.S_IFREG
        require(
            kind in (0, expected)
            and not item.flag_bits & 1
            and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
            f"Недопустимый тип ZIP {name}",
        )
        total += item.file_size
        require(item.file_size <= max_item and total <= max_bytes, f"Превышен размер ZIP {name}")
        if item.is_dir():
            require(item.file_size == 0, f"Непустая папка ZIP {name}")
        else:
            files.append(item)
    return files


@contextmanager
def checked_tar(
    path: Path, *, max_bytes: int, max_count: int
) -> Iterator[tuple[tarfile.TarFile, dict[str, tarfile.TarInfo]]]:
    # Ограничиваем и служебные заголовки TAR, проверяем CRC gzip до выдачи записей.
    with gzip.open(path, "rb") as source, tempfile.TemporaryFile() as spool:
        while chunk := source.read(1024 * 1024):
            require(spool.tell() + len(chunk) <= max_bytes, "Превышен размер TAR")
            spool.write(chunk)
        spool.seek(0)
        with tarfile.open(fileobj=spool, mode="r:") as archive:
            seen: set[str] = set()
            files = {}
            total = 0
            for entry in archive:
                check_name(entry.name, seen)
                total += entry.size
                require(
                    len(seen) <= max_count and 0 <= entry.size and total <= max_bytes,
                    "Превышен лимит TAR",
                )
                require(
                    (entry.isdir() and entry.size == 0)
                    or (entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and entry.sparse is None),
                    f"Недопустимый тип TAR {entry.name}",
                )
                if entry.isfile():
                    files[entry.name] = entry
            yield archive, files
