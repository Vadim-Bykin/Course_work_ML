"""Локальная подготовка, проверка и сверка с принятым lock-файлом."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from clip_lab.datasets import (
    BloodMnistAdapter,
    Cifar10Adapter,
    DatasetError,
    EuroSatAdapter,
    PublishedLists,
    prepare_dataset,
    read_lock,
    validate_dataset,
    verify_lock,
)

_ADAPTERS = {
    cls.spec.dataset_id: cls for cls in (Cifar10Adapter, EuroSatAdapter, BloodMnistAdapter)
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Подготовить локальный архив")
    prepare.add_argument("dataset", choices=sorted(_ADAPTERS))
    prepare.add_argument("archive", type=Path)
    prepare.add_argument("--root", type=Path, default=Path("data"))
    policy = prepare.add_mutually_exclusive_group()
    policy.add_argument("--torchgeo", type=Path, help="Закреплённые списки TorchGeo без Google")
    policy.add_argument("--lists", type=Path, nargs=2, metavar=("GOOGLE", "TORCHGEO"))
    policy.add_argument("--d03", action="store_true", help="Только после согласования резерва D03")
    commands.add_parser("validate", help="Проверить техническую целостность версии").add_argument(
        "path", type=Path
    )
    commands.add_parser(
        "verify-lock", help="Сверить комплект, спецификации и решения по аудиту"
    ).add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            if (args.dataset == "eurosat_rgb") != bool(args.lists or args.torchgeo or args.d03):
                parser.error(
                    "Только для EuroSAT укажите --torchgeo DIR, --lists GOOGLE TORCHGEO либо --d03"
                )
            lists = PublishedLists(*args.lists) if args.lists else None
            if args.torchgeo:
                lists = PublishedLists(None, args.torchgeo)
            adapter = _ADAPTERS[args.dataset]()
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[1],
                capture_output=True,
                text=True,
                check=True,
            )
            path = prepare_dataset(
                adapter,
                args.archive,
                args.root,
                lists=lists,
                d03=args.d03,
                code_revision=revision.stdout.strip(),
            )
            print(path)
            info = json.loads((path / "manifest.json").read_bytes())
        elif args.action == "validate":
            adapter = _ADAPTERS.get(args.path.parent.name)
            info = validate_dataset(args.path, adapter().spec if adapter else None)
            print(info["dataset_id"], info["prepared_version"], info["counts"])
        else:
            verify_lock(read_lock(), args.paths)
            print("Комплект соответствует спецификациям, решениям и datasets.lock.json")
            return
        print("Проверена только техническая целостность версии.", file=sys.stderr)
        if info["audit"]["review_required"]:
            print("Требуется разбор совпадений RGB или пересечений групп в audit/", file=sys.stderr)
    except (DatasetError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
