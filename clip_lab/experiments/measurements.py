"""Одно окно D09 на процесс. Историей повторов и публикацией владеет сценарий."""

import ctypes
import math
import statistics
import sys
import threading
import time
from collections.abc import Callable, Sequence
from ctypes import wintypes
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from typing import Literal, Protocol

type Operation = Literal["image_batch", "texts", "gallery_build"]
type Kind = Literal["baseline", "internal", "final"]

# Единое окно для всех вызовов в процессе, включая вложенные и разные Policy.
MEASUREMENT_WINDOW = threading.Lock()
_STEP = 10_000_000


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} должно быть целым числом от {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class Policy:
    """Условия одного вызова. Индекс CUDA задаётся явно, None означает CPU."""

    operation: Operation
    attempt: str
    conditions: str
    batch_size: int
    cuda_index: int | None
    number: int
    phase: Literal["measurement", "warmup"] = "measurement"

    def __post_init__(self) -> None:
        if self.operation not in ("image_batch", "texts", "gallery_build"):
            raise ValueError("Неизвестная операция D09")
        for key in (self.attempt, self.conditions):
            if type(key) is not str or not key.strip():
                raise ValueError("Нужны идентификаторы попытки и условий")
        if _integer(self.batch_size, "B", 1) > 128:
            raise ValueError("Пакет превышает размер входа")
        if self.cuda_index is not None:
            _integer(self.cuda_index, "Индекс CUDA")
        if self.phase not in ("measurement", "warmup"):
            raise ValueError("Недопустимая фаза D09")
        if self.phase == "warmup" and self.operation == "gallery_build":
            raise ValueError("Перед построениями отдельно прогревается модель")
        limit = 5 if self.phase == "warmup" else self.count
        if _integer(self.number, "Номер", 1) > limit:
            raise ValueError("Лишний повтор")

    @property
    def count(self) -> int:
        return 3 if self.operation == "gallery_build" else 10

    @property
    def units(self) -> int:
        if self.operation == "image_batch":
            return self.batch_size
        return 3 if self.operation == "texts" else 128

    @property
    def cache(self) -> str:
        return "fresh" if self.operation == "gallery_build" else "ram"


@dataclass(frozen=True, slots=True)
class BuildResult[T]:
    """Результат новой публикации с фактическим числом закодированных строк."""

    output: T
    encoded_rows: int


class _Counters(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS_EX на Windows x64."""

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class WorkingSet:
    """Текущий Working Set процесса Python. Буфер отдельный для каждого чтения."""

    def __init__(self) -> None:
        if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
            raise OSError("Для счётчика Working Set требуется Windows x64")
        if (
            ctypes.sizeof(_Counters) != 80
            or ctypes.alignment(_Counters) != 8
            or _Counters.PeakWorkingSetSize.offset != 8
            or _Counters.WorkingSetSize.offset != 16
            or _Counters.PrivateUsage.offset != 72
        ):
            raise RuntimeError("Неверная разметка PROCESS_MEMORY_COUNTERS_EX")
        current = ctypes.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
        current.argtypes = []
        current.restype = wintypes.HANDLE
        self._process = current()
        self._read = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        self._read.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        self._read.restype = wintypes.BOOL

    def __call__(self) -> int:
        buffer = _Counters(cb=ctypes.sizeof(_Counters))
        if not self._read(self._process, ctypes.byref(buffer), buffer.cb):
            code = ctypes.get_last_error()
            raise ctypes.WinError(code)
        return buffer.WorkingSetSize


class Cuda(Protocol):
    """Подмножество torch.cuda с обязательным индексом устройства."""

    def synchronize(self, device: int) -> None: ...
    def reset_peak_memory_stats(self, device: int) -> None: ...
    def memory_allocated(self, device: int) -> int: ...
    def memory_reserved(self, device: int) -> int: ...
    def max_memory_allocated(self, device: int) -> int: ...
    def max_memory_reserved(self, device: int) -> int: ...


def _torch_cuda() -> Cuda:
    from torch import cuda

    return cuda


@dataclass(frozen=True, slots=True)
class Vram:
    allocated: int | None = None
    reserved: int | None = None
    peak_allocated: int | None = None
    peak_reserved: int | None = None

    def check(self, index: int | None) -> None:
        a, r, pa, pr = self.allocated, self.reserved, self.peak_allocated, self.peak_reserved
        if index is None:
            if self != Vram():
                raise ValueError("Для CPU недопустимы показания CUDA")
            return
        if any(type(x) is not int or x < 0 for x in (a, r, pa, pr)):
            raise ValueError("Ожидались целые байты VRAM")
        if not (a <= r <= pr and a <= pa <= pr):
            raise ValueError("Противоречивые показания VRAM")


@dataclass(frozen=True, slots=True)
class _Reading:
    kind: Kind
    at: int | None
    value: int


@dataclass(frozen=True, slots=True)
class Issue:
    stage: str
    error: BaseException
    at: int | None = None


@dataclass(frozen=True, slots=True)
class Repeat:
    """Снимок без выхода операции. Абсолютные метки остаются в памяти."""

    policy: Policy
    t0: int | None
    t1: int | None
    readings: tuple[_Reading, ...]
    vram: Vram
    encoded_rows: int | None
    failed: bool = False
    ram_errors: tuple[tuple[int, str, int], ...] = ()

    @property
    def duration_ns(self) -> int | None:
        if self.t0 is not None and self.t1 is not None and self.t1 > self.t0:
            return self.t1 - self.t0
        return None

    def _ram(self) -> dict:
        points = self.readings
        if not self.failed:
            for point in points:
                _integer(point.value, "RAM, байт")
                _integer(point.at, "Метка RAM")
        base = next((p.value for p in points if p.kind == "baseline"), None)
        final = next((p.value for p in points if p.kind == "final"), None)
        peak = max((p.value for p in points), default=None)
        samples = [
            dict(offset_ns=p.at - self.t0, bytes=p.value, kind=p.kind)
            for p in points
            if self.t0 is not None and p.at is not None
        ]
        gaps = [b["offset_ns"] - a["offset_ns"] for a, b in pairwise(samples)]
        intervals = gaps if samples and all(g > 0 for g in gaps) else None
        count = sum(p.kind == "internal" for p in points)
        boundaries = base is not None and final is not None
        if not self.failed:
            if (
                not boundaries
                or len(samples) != count + 2
                or samples[0]["kind"] != "baseline"
                or samples[-1]["kind"] != "final"
                or samples[0]["offset_ns"] > 0
                or samples[-1]["offset_ns"] < self.duration_ns
                or intervals is None
                or any(not 0 < s["offset_ns"] < self.duration_ns for s in samples[1:-1])
                or self.ram_errors
            ):
                raise ValueError("Нарушены границы или порядок отсчётов RAM")
        return dict(
            ram_baseline=base,
            ram_final=final,
            ram_max_observed=peak,
            ram_delta=peak - base if base is not None else None,
            ram_samples=samples,
            ram_intervals_ns=intervals,
            ram_internal_count=count if self.t0 is not None else None,
            ram_largest_gap_ns=max(intervals) if intervals else None,
            ram_boundaries_only=count == 0 if boundaries else None,
            ram_errors=[
                dict(offset_ns=offset, kind=kind, code=code)
                for offset, kind, code in self.ram_errors
            ],
        )

    def row(self) -> dict:
        """Поля повтора без квитанции. Для неполных данных см. ограничения A."""
        p = self.policy
        build = p.operation == "gallery_build"
        duration = self.duration_ns
        speed = None
        if not self.failed:
            _integer(self.t0, "t0")
            _integer(self.t1, "t1")
            if duration is None:
                raise ValueError("Неположительная или неизвестная длительность")
            self.vram.check(p.cuda_index)
            if build and _integer(self.encoded_rows, "Число строк") != p.units:
                raise ValueError("Неполное построение галереи")
            if p.phase == "measurement":
                speed = p.units * 10**9 / duration
                if not math.isfinite(speed) or speed <= 0:
                    raise ValueError("Недопустимая скорость")
        return dict(
            operation=p.operation,
            number=p.number,
            phase=p.phase,
            device="cpu" if p.cuda_index is None else "cuda",
            units=p.units,
            batch_size=p.batch_size,
            cache=p.cache,
            duration_ns=duration,
            speed=speed,
            status="failed" if self.failed else "completed",
            build=p.number if build else None,
            encoded_rows=self.encoded_rows,
            **self._ram(),
            **asdict(self.vram),
        )


class _ControlRepeat(Repeat):
    """Контроль X не имеет показаний RAM и не входит в серии D09."""

    def _ram(self) -> dict:
        return {}


@dataclass(frozen=True, slots=True)
class Measurements[T]:
    repeat: Repeat
    result: T


@dataclass(frozen=True, slots=True)
class Failure:
    partial: Repeat
    issues: tuple[Issue, ...]
    raw_internal: tuple[_Reading, ...] = ()


def failure_of(error: BaseException) -> Failure | None:
    """Диагностика на исходном исключении, включая KeyboardInterrupt и OOM."""
    return getattr(error, "_measurement_failure", None)


def _primary_error(issues: Sequence[Issue]) -> BaseException:
    """Выбираем причину без перестановки зарегистрированных событий."""
    for issue in issues:
        if isinstance(issue.error, KeyboardInterrupt):
            return issue.error
    return next((i.error for i in issues if i.stage == "operation"), issues[0].error)


def _next_deadline(t0: int, at: int) -> int:
    return t0 + ((at - t0) // _STEP + 1) * _STEP


class _Timer:
    def __init__(self, clock: Callable[[], int]):
        self.clock = clock
        self.t0: int | None = None
        self.t1: int | None = None
        self.issues: list[Issue] = []

    def now(self) -> int:
        return _integer(self.clock(), "Время, нс")


class _Sampler(_Timer):
    def __init__(self, clock: Callable[[], int], ram: Callable[[], int]):
        super().__init__(clock)
        self.ram = ram
        self.ready = threading.Event()
        self.start = threading.Event()
        self.stop = threading.Event()
        self.done = threading.Event()
        self._closing = False
        self.thread = threading.Thread(target=self._poll, name="clip-lab-ram")
        self.baseline: _Reading | None = None
        self.final: _Reading | None = None
        self.internal: list[_Reading] = []

    def read(self, kind: Kind) -> _Reading | None:
        try:
            value = self.ram()
        except BaseException as exc:
            try:
                at = self.now()
            except BaseException as secondary:
                self.issues.extend((Issue(kind, exc), Issue("clock", secondary)))
            else:
                self.issues.append(Issue(kind, exc, at))
            return None
        try:
            at = self.now()
        except BaseException as exc:
            self.issues.append(Issue("clock", exc))
            at = None
        try:
            return _Reading(kind, at, _integer(value, "RAM, байт"))
        except ValueError as exc:
            self.issues.append(Issue(kind, exc, at))
            return None

    def _poll(self) -> None:
        try:
            self.ready.set()
            # Резервный выход, если сигнал старта до t0 передать не удалось.
            while not self.start.wait(timeout=0.1):
                if self._closing:
                    return
            if self._closing:
                return
            previous = t0 = self.t0
            deadline = t0 + _STEP
            while not self._closing:
                now = self.now()
                if now < previous:
                    raise ValueError("Часы опроса идут назад")
                previous = now
                if now < deadline:
                    if self.stop.wait((deadline - now) / 10**9):
                        break
                    continue
                if self._closing:
                    break
                point = self.read("internal")
                if point is None:
                    break
                if point.at is None:
                    self.internal.append(point)
                    break
                if point.at < now:
                    raise ValueError("Часы чтения RAM идут назад")
                self.internal.append(point)
                previous = point.at
                deadline = _next_deadline(t0, point.at)
        except BaseException as exc:
            self.issues.append(Issue("worker", exc))
        finally:
            self.done.set()

    def _cleanup_step(self, stage: str, action: Callable[[], object]) -> None:
        # Сигналы и ожидания идемпотентны. Повторяем только оборванный шаг один раз.
        for _ in range(2):
            try:
                action()
                return
            except BaseException as exc:
                self.issues.append(Issue(stage, exc))

    def close(self) -> None:
        self._closing = True
        self._cleanup_step("stop", self.stop.set)
        self._cleanup_step("start", self.start.set)  # Отказ до t0.
        if self.thread.ident is not None:
            self._cleanup_step("wait", self.done.wait)
            self._cleanup_step("join", self.thread.join)

    def snapshot(self, policy: Policy, vram: Vram, encoded_rows: int | None) -> Repeat:
        # Только после join. Время чтения относится к возврату из API.
        points = [self.baseline] if self.baseline else []
        if self.t0 is not None and self.t1 is not None:
            points.extend(p for p in self.internal if p.at is not None and self.t0 < p.at < self.t1)
        if self.final:
            points.append(self.final)
        errors = []
        for issue in self.issues:
            code = getattr(issue.error, "winerror", None)
            if (
                issue.stage in ("baseline", "internal", "final")
                and type(code) is int
                and code >= 0
                and self.t0 is not None
                and issue.at is not None
            ):
                errors.append((issue.at - self.t0, issue.stage, code))
        return Repeat(
            policy,
            self.t0,
            self.t1,
            tuple(points),
            vram,
            encoded_rows,
            bool(self.issues),
            tuple(errors),
        )


def measure[I, T](
    operation: Callable[[I], T],
    inputs: I,
    policy: Policy,
    *,
    clock: Callable[[], int] = time.perf_counter_ns,
    ram: Callable[[], int] | None = None,
    cuda: Cuda | None = None,
) -> Measurements[T]:
    """Выполнить один повтор. Результат и запись доступны после остановки опроса."""
    return _run(operation, inputs, policy, clock, ram, cuda, sample_ram=True)


def _run[I, T](
    operation: Callable[[I], T],
    inputs: I,
    policy: Policy,
    clock: Callable[[], int],
    ram: Callable[[], int] | None,
    cuda: Cuda | None,
    *,
    sample_ram: bool,
) -> Measurements[T]:
    if not callable(operation) or not isinstance(policy, Policy):
        raise TypeError("Нужны операция и Policy")
    if not MEASUREMENT_WINDOW.acquire(blocking=False):
        raise RuntimeError("Окно измерений уже занято")
    try:
        sampler = None
        try:
            if sample_ram:
                sampler = _Sampler(clock, ram if ram is not None else WorkingSet())
        except BaseException as exc:
            partial = Repeat(policy, None, None, (), Vram(), None, failed=True)
            vars(exc)["_measurement_failure"] = Failure(partial, (Issue("prepare", exc),))
            raise
        return _measure(operation, inputs, policy, clock, sampler, cuda)
    finally:
        MEASUREMENT_WINDOW.release()


def _measure[I, T](
    operation: Callable[[I], T],
    inputs: I,
    policy: Policy,
    clock: Callable[[], int],
    sampler: _Sampler | None,
    cuda: Cuda | None,
) -> Measurements[T]:
    timer = sampler if sampler is not None else _Timer(clock)
    device = policy.cuda_index
    vram = Vram()
    reset = False
    result = None
    issues = timer.issues
    stage = "thread"
    try:
        if sampler is not None:
            sampler.thread.start()
            sampler.ready.wait()
        if device is not None:
            stage = "cuda"
            if cuda is None:
                cuda = _torch_cuda()
            cuda.synchronize(device)
            cuda.reset_peak_memory_stats(device)
            reset = True
            vram = replace(vram, allocated=_integer(cuda.memory_allocated(device), "allocated"))
            vram = replace(vram, reserved=_integer(cuda.memory_reserved(device), "reserved"))
            if vram.allocated > vram.reserved:
                raise ValueError("Исходное allocated превышает reserved")
        if sampler is not None:
            stage = "baseline"
            sampler.baseline = sampler.read("baseline")
        if not issues:
            stage = "t0"
            if sampler is None:
                timer.t0 = timer.now()
            else:
                sampler.t0 = sampler.now()
                sampler.start.set()
            try:
                result = operation(inputs)
            except BaseException as exc:
                issues.append(Issue("operation", exc))
            if device is not None:
                try:
                    cuda.synchronize(device)
                except BaseException as exc:
                    issues.append(Issue("synchronize", exc))
            try:
                timer.t1 = timer.now()
            except BaseException as exc:
                issues.append(Issue("t1", exc))
            if sampler is not None:
                stage = "final"
                sampler.final = sampler.read("final")
    except BaseException as exc:
        issues.append(Issue(stage, exc))
    finally:
        if sampler is not None:
            sampler.close()

    if reset:
        try:
            vram = replace(vram, peak_allocated=_integer(cuda.max_memory_allocated(device), "peak"))
        except BaseException as exc:
            issues.append(Issue("peak_allocated", exc))
        try:
            vram = replace(vram, peak_reserved=_integer(cuda.max_memory_reserved(device), "peak"))
        except BaseException as exc:
            issues.append(Issue("peak_reserved", exc))

    encoded_rows = None
    if policy.operation == "gallery_build":
        if isinstance(result, BuildResult):
            if type(result.encoded_rows) is int and result.encoded_rows >= 0:
                encoded_rows = result.encoded_rows
            if result.output is None:
                issues.append(Issue("output", ValueError("Нет ссылки на публикацию")))
        elif not issues:
            issues.append(Issue("output", ValueError("Построение должно вернуть BuildResult")))
        else:
            for issue in issues:
                count = getattr(issue.error, "_gallery_encoded_rows", None)
                if issue.stage == "operation" and type(count) is int and 0 <= count <= policy.units:
                    encoded_rows = count
    repeat = (
        sampler.snapshot(policy, vram, encoded_rows)
        if sampler is not None
        else _ControlRepeat(policy, timer.t0, timer.t1, (), vram, encoded_rows, bool(issues))
    )
    if not issues:
        try:
            repeat.row()
        except BaseException as exc:
            issues.append(Issue("validation", exc))
            repeat = replace(repeat, failed=True)
    if issues:
        primary = _primary_error(issues)
        vars(primary)["_measurement_failure"] = Failure(
            repeat, tuple(issues), tuple(sampler.internal) if sampler is not None else ()
        )
        raise primary
    return Measurements(repeat, result)


def summarize(repeats: Sequence[Repeat]) -> dict[str, int | float | None]:
    """Сводка одной операции D09 в порядке выполнения. Пропуски недопустимы."""
    if not repeats:
        raise ValueError("Нет измерений")
    first = repeats[0].policy
    if first.phase != "measurement" or len(repeats) != first.count:
        raise ValueError("Требуется полная измерительная серия D09")
    rows = []
    for number, repeat in enumerate(repeats, 1):
        if (
            isinstance(repeat, _ControlRepeat)
            or repeat.failed
            or repeat.policy != replace(first, number=number)
        ):
            raise ValueError("Сбой, разные условия или неверный порядок повторов D09")
        rows.append(repeat.row())
    times = [r["duration_ns"] for r in rows]
    return dict(
        median_ns=statistics.median(times),
        mean_ns=statistics.mean(times),
        min_ns=min(times),
        max_ns=max(times),
        std_ns=statistics.pstdev(times),
        median_speed=statistics.median(r["speed"] for r in rows),
        ram_max_observed=max(r["ram_max_observed"] for r in rows),
        peak_allocated=max(r["peak_allocated"] for r in rows)
        if first.cuda_index is not None
        else None,
        peak_reserved=max(r["peak_reserved"] for r in rows)
        if first.cuda_index is not None
        else None,
    )
