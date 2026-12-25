"""Наблюдение фазы B. Установить до импорта вычислительных модулей."""

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar
from uuid import UUID


class AccessTrace:
    """Один процесс, один активный наблюдатель. Содержимое и пути вне списка не пишем."""

    _active: ClassVar["AccessTrace | None"] = None
    _installed = False

    def __init__(self, root: Path) -> None:
        self.root = root
        code = Path(__file__).absolute().parents[1]
        self._runtime = (code, code.parent / ".venv", Path(sys.base_prefix), Path(sys.prefix))
        self._number = 0
        self._events: list[tuple[int, str]] = []
        self._denied = False
        self._inputs = {
            root / "configs/pilot.json": "profile",
            root / "configs/model.json": "model",
            root / "data/pilot-inputs/bloodmnist-train.json": "verified_part",
        }
        self._uid = None
        self._staging = set()

    def train(self, directory: Path) -> None:
        for name in ("splits/train.csv", "images/train.npy"):
            self._inputs[directory / name] = name

    def outputs(self, uid: str | None) -> None:
        self._uid = uid
        self._staging.clear()

    def _record(self, label: str) -> None:
        self._number += 1
        self._events.append((self._number, label))

    def _deny(self) -> None:
        self._denied = True
        self._record("denied")
        raise PermissionError("Запрещённое обращение в фазе B")

    def _path(self, event: str, raw: object) -> None:
        if isinstance(raw, int):
            return
        path = Path(os.path.abspath(os.fsdecode(raw or ".")))
        if path in self._inputs:
            if event != "open":
                self._deny()
            self._record(self._inputs[path])
            return
        if not path.is_relative_to(self.root):
            # Код и библиотеки могут находиться вне дерева изолированной копии.
            if not any(path.is_relative_to(base) for base in self._runtime):
                self._deny()
            self._record("runtime")
            return
        rel = path.relative_to(self.root).as_posix().lower()
        if rel in (".", "clip_lab") or rel.startswith(
            ("clip_lab/", ".venv/", ".python/", ".cache/huggingface/")
        ):
            self._record("runtime")
            return
        if event == "os.mkdir":
            if rel in (
                "data/runs",
                "data/features",
                "data/features/pilot",
                "data/features/staging",
            ):
                return
            if path.parent == self.root / "data/runs" and self._uid is None:
                if str(UUID(path.name)) == path.name and UUID(path.name).version == 4:
                    self._uid = path.name
            if path.parent == self.root / "data/features/staging" and self._uid:
                self._staging.add(path)
        if self._uid and any(
            path.is_relative_to(base)
            for base in (
                self.root / "data/runs" / self._uid,
                self.root / "data/features/pilot" / self._uid,
                *self._staging,
            )
        ):
            self._record("output")
            return
        self._deny()

    def _event(self, event: str, args: tuple) -> None:
        if event == "clip_lab.pilot.probe":
            self._record("probe")
        elif event in ("open", "os.listdir", "os.scandir", "os.mkdir"):
            self._path(event, args[0])
        elif event == "mmap.__new__":
            self._record("mmap")
        elif event in ("os.system", "subprocess.Popen", "os.chdir", "socket.connect"):
            self._deny()

    def check(self) -> int:
        previous = self._number
        sys.audit("clip_lab.pilot.probe")
        if (
            self is not self._active
            or self._denied
            or self._number != previous + 1
            or len(self._events) != self._number
            or self._events[-1] != (self._number, "probe")
        ):
            raise PermissionError("Нет непрерывного подтверждения доступа фазы B")
        return self._number

    def observed(self, start: int, *required: str) -> list[str]:
        self.check()
        events = self._events[start:]
        if any(i != index for index, (i, _) in enumerate(events, start + 1)):
            self._deny()
        seen = list(dict.fromkeys(label for _, label in events if label in required))
        if set(seen) != set(required):
            raise PermissionError("Неполный след фазы B")
        return seen


def _audit(event: str, args: tuple) -> None:
    trace = AccessTrace._active
    if trace is not None:
        try:
            trace._event(event, args)
        except BaseException:
            trace._denied = True
            raise


@contextmanager
def observe_pilot(root: Path) -> Iterator[AccessTrace]:
    """Внешняя граница. После выхода свидетельство утрачивает силу."""
    if AccessTrace._active is not None or not root.is_absolute():
        raise ValueError("Нужен отдельный процесс фазы B и абсолютный корень")
    if not AccessTrace._installed:
        sys.addaudithook(_audit)
        AccessTrace._installed = True
    trace = AccessTrace(root)
    AccessTrace._active = trace
    try:
        trace.check()
        yield trace
        trace.check()
    finally:
        AccessTrace._active = None
