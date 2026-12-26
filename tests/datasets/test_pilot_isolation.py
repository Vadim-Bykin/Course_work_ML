"""Внешний контроль U11 и отдельный узел D1 для данных B2."""

import ast
import json
import mmap
import os
import shutil
import subprocess
import sys
from collections import Counter
from importlib.util import cache_from_source
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from clip_lab.datasets.pilot_input import _regular

from .test_pilot_input import EXTRACT, INPUTS, NPY, PIN, PROFILE, ROOT, make_inputs, update

MODULES = ("__init__", "audit", "base", "integrity", "pilot_input", "prepare", "splits", "storage")
CODE = ("clip_lab/__init__.py", *(f"clip_lab/datasets/{m}.py" for m in MODULES))
CHILD = Path(__file__).with_name("_pilot_child.py")
PYTHON = ROOT / ".venv/Scripts/python.exe"
PACKAGES = ROOT / ".venv/Lib/site-packages"
STDLIB = Path(sys.base_prefix)


def copy_tree(root: Path, source: Path, omit: str):
    files = {root / name: ROOT / name for name in CODE}
    files.update({root / name: source / name for name in INPUTS if name != omit})
    for path in files.values():
        assert _regular(path), f"Нет файла {path}"
    required = sum(p.stat().st_size for p in files.values())
    assert shutil.disk_usage(root).free > required, f"Нужно {required} байт"
    for target, path in files.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        assert _regular(target) and target.stat().st_size == path.stat().st_size
    assert {p for p in root.rglob("*") if p.is_file()} == set(files)


def events(trace):
    assert trace.endswith("\n"), "Нет полного журнала"
    entries = [ast.literal_eval(line) for line in trace.splitlines()]
    assert entries and entries[0][1:] == ("start", None) and entries[-1][1:] == ("end", None)
    assert [n for n, _, _ in entries] == list(range(1, len(entries) + 1))
    for kind in ("start", "origins", "result", "end"):
        assert sum(k == kind for _, k, _ in entries) == 1
    return entries


def inspect_trace(root, trace):
    code = {root / name for name in CODE}
    cache = {Path(cache_from_source(str(file))) for file in code}
    inputs = {root / name: name for name in INPUTS}
    opened = Counter()
    forbidden = []
    mappings = []
    for _, kind, payload in events(trace):
        if kind == "open":
            if isinstance(payload, int):
                forbidden.append(payload)
                continue
            path = Path(os.path.abspath(root / os.fsdecode(payload)))
            if path in inputs:
                opened[inputs[path]] += 1
            elif (
                path not in code | cache
                and not path.is_relative_to(STDLIB)
                and not path.is_relative_to(PACKAGES)
            ):
                forbidden.append(path)
        elif kind == "mmap":
            assert opened[NPY] and payload[0] >= 0 and payload[2] == mmap.ACCESS_READ
            assert payload[1] == (root / NPY).stat().st_size
            mappings.append(payload)
        elif kind == "origins":
            assert {Path(p) for p in payload.values()} == code
            for name, p in payload.items():
                assert Path(p) in (
                    root / (name.replace(".", "/") + ".py"),
                    root / name.replace(".", "/") / "__init__.py",
                )
        elif kind == "result":
            result = payload
        else:
            assert kind in ("start", "end"), (kind, payload)
    assert not forbidden, f"Запрещённые попытки {forbidden}"
    print("open", dict(opened), "mmap", mappings, "forbidden", len(forbidden), flush=True)
    if "refused" not in result:
        assert set(opened) == set(INPUTS)
        assert len(mappings) == 1
    return result, opened


def isolated(source, pin, *, omit="", probe=""):
    assert Path(sys.executable) == PYTHON and _regular(CHILD)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        copy_tree(root, source, omit)
        options = dict(
            cwd=tmp,
            stdlib=str(STDLIB),
            packages=str(PACKAGES),
            synthetic=source != ROOT,
            pin=pin,
            probe=probe,
        )
        child = subprocess.run(
            [str(PYTHON), "-I", "-S", "-B", "-X", "utf8", "-c", CHILD.read_text(encoding="utf-8")],
            cwd=root,
            env={k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")},
            input=json.dumps(options),
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=180,
        )
        assert child.returncode == 0, child.stderr
        return inspect_trace(root, child.stdout)


def test_u11(tmp_path):
    result, _ = isolated(tmp_path, make_inputs(tmp_path))
    assert result["rows"] == 130 and result["rgb"] == 128 and result["tail"] == 127


@pytest.mark.parametrize("omit", INPUTS)
def test_missing(tmp_path, omit):
    result, _ = isolated(tmp_path, make_inputs(tmp_path), omit=omit)
    assert Path(omit).name in result["refused"]


@pytest.mark.parametrize("name", INPUTS)
def test_damaged(tmp_path, name):
    pin = make_inputs(tmp_path)
    with (tmp_path / name).open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"!")
    result, _ = isolated(tmp_path, pin)
    assert "refused" in result


def test_replacement(tmp_path):
    pin = make_inputs(tmp_path)
    altered = update(tmp_path, EXTRACT, images_sha256="0" * 64)
    update(tmp_path, PROFILE, verified_part_sha256=altered)
    result, opened = isolated(tmp_path, pin)
    assert "H профиля" in result["refused"] and opened == {PROFILE: 1}


@pytest.mark.parametrize("absolute", [False, True])
def test_caught_attempt(tmp_path, absolute):
    probe = tmp_path / "references/train.csv" if absolute else Path("configs/datasets.lock.json")
    with pytest.raises(AssertionError, match="Запрещённые попытки"):
        isolated(tmp_path, make_inputs(tmp_path), probe=str(probe))


@pytest.mark.parametrize("trace", ["", "(1,'start',None)\n", "(1,'start',None)\n(3,'end',None)\n"])
def test_missing_trace(trace):
    with pytest.raises(AssertionError):
        events(trace)


@pytest.mark.dataset_integration
def test_d1_train():
    # H профиля PIN из внешнего ревью B2 передан независимо от копируемых байтов.
    result, _ = isolated(ROOT, PIN)
    print(result)
    assert result == dict(
        rows=11959,
        rgb=128,
        tail=127,
        shape=(224, 224, 3),
        profile=PIN,
        extract="ea80d13e0ee249c400cc3bde918107dd69e556e9819264603b3a2c850c61f1de",
        file="fe390e56b3a9d38e7bdf810d2f39f94511ea32b05b8aa6d2279e0725c602b687",
        csv="60103ed666c4e15998ac28c55f57f48a5963c591c84ec65adf59446a5fca14b0",
        npy="83902e30b4a79ed54e8eabbf1abea24e3d5ef86bcd3632612ada90e0033303be",
        ids="95dc502631db45043fdd93eca90192339441ac584c68bea402939fd0c45585e4",
        tail_ids="0e05d1ba09684c991a7f4ec723a5951989a45d3742ada58844b2fa60c111ae9f",
    )
