"""Воспроизводимый аудит пикселей, документированных групп и одной известной пары."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass

from .base import DatasetSpec, canonical, fingerprint, read_lock, require

DUPLICATES = ("content_sha256", "sample_id", "split", "class_id", "conflict")
GROUPS = ("group_id", "sample_id", "split", "overlap")


@dataclass(frozen=True)
class Audit:
    summary: dict
    duplicates: list[tuple]
    groups: list[tuple]


def inspect_records(
    digests: dict[str, str],
    labels: dict[str, int],
    parts: dict[str, str],
    group_ids: dict[str, str],
) -> Audit:
    """Одинаковый порядок по sample_id при подготовке и проверке сохранённых строк."""
    by_digest = defaultdict(list)
    groups = defaultdict(list)
    for sid in sorted(digests):
        by_digest[digests[sid]].append(sid)
        if group_ids.get(sid):
            groups[group_ids[sid]].append(sid)
    duplicate_sets = [items for items in by_digest.values() if len(items) > 1]
    conflicts = 0
    duplicate_rows = []
    for items in duplicate_sets:
        conflict = len({labels[i] for i in items}) > 1
        conflicts += int(conflict)
        for sid in items:
            duplicate_rows.append((digests[sid], sid, parts[sid], labels[sid], int(conflict)))
    overlaps = {g for g, items in groups.items() if len({parts[i] for i in items}) > 1}
    group_rows = [
        (g, i, parts[i], int(g in overlaps)) for g, items in groups.items() for i in items
    ]
    known = len(group_rows)
    status = "verified" if known == len(digests) else "insufficient_metadata"
    if not groups:
        status = "metadata_unavailable"
    if overlaps:
        status = "overlap_detected"
    summary = {
        "exact_duplicate_sets": len(duplicate_sets),
        "conflicting_sets": conflicts,
        "group_status": status,
        "group_coverage": known,
        "groups_in_multiple_splits": len(overlaps),
        "review_required": bool(duplicate_sets or overlaps),
        "near_duplicates_checked": False,
        "independence_established": False,
    }
    return Audit(summary, duplicate_rows, group_rows)


def _sensitivity(spec: DatasetSpec, audit: Audit, plan: dict) -> dict:
    indices = plan["test_indices"]
    require(
        isinstance(indices, list)
        and all(type(i) is int and 0 <= i < spec.counts["test"] for i in indices)
        and indices == sorted(set(indices)),
        "Индексы дополнительной оценки",
    )
    ids = [spec.sample_id(("test_images", i)) for i in indices]
    other = {digest for digest, _, part, _, _ in audit.duplicates if part in ("train", "val")}
    test = {
        sid for digest, sid, part, _, _ in audit.duplicates if part == "test" and digest in other
    }
    require(
        len(ids) == len(test)
        and set(ids) == test
        and fingerprint(ids) == plan["sample_ids_sha256"],
        "Список исключений не совпадает с аудитом test",
    )
    total = spec.counts["test"]
    return {**plan, "sample_ids": ids, "official": total, "duplicate-excluded": total - len(ids)}


def checked_report(spec: DatasetSpec, sha: str, audit: Audit, duplicates_sha: str) -> dict:
    """Проверка по независимому решению до публикации и при полном перечитывании."""
    summary = audit.summary
    pins = read_lock() if spec.dataset_id == "bloodmnist_224" else {}
    exception = pins.get("bloodmnist_exception")
    if not summary["conflicting_sets"]:
        require(
            not exception or exception["version"] != spec.source["version"],
            "Согласованная конфликтующая пара отсутствует",
        )
        return summary
    require(
        summary["conflicting_sets"] == 1 and isinstance(exception, dict),
        "Конфликт меток одинаковых RGB вне согласованного исключения",
    )
    require(
        exception["dataset_id"] == spec.dataset_id
        and exception["version"] == spec.source["version"]
        and exception["md5"] == spec.source["md5"]
        and exception["local_sha256"] == sha,
        "Исключение относится к другой поставке",
    )
    reason = exception["reason"]
    require(isinstance(reason, str) and bool(reason.strip()), "Отсутствует основание исключения")
    rows = [row for row in audit.duplicates if row[-1]]
    members = exception["members"]
    require(len(rows) == len(members) == 2, "Ожидалась ровно одна пара")
    for member, part in zip(members, ("train", "test"), strict=True):
        key = part + "_images"
        index = member["index"]
        sid = spec.sample_id((key, index))
        require(
            member["key"] == key
            and index < spec.counts[part]
            and sid == member["sample_id"]
            and type(member["class_id"]) is int
            and (exception["content_sha256"], sid, part, member["class_id"], 1) in rows,
            f"Изменён участник конфликта {part}",
        )
    prior = hashlib.sha256(canonical(summary) + b"\n").hexdigest()
    require(
        exception["duplicates_sha256"] == duplicates_sha
        and exception["prior_validation_sha256"] == prior,
        "Расхождение с исходным аудитом BloodMNIST",
    )
    return {
        **summary,
        "conflict_status": "retained_by_source_exception",
        "conflict_exception": exception,
        "sensitivity": _sensitivity(spec, audit, pins["bloodmnist_sensitivity"]),
    }
