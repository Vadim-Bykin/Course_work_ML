"""Проверки состояния модели, проекций и нормированных представлений."""

import hashlib

import torch

from clip_lab.runtime import check_fp32

ATOL, RTOL = 1e-4, 1e-3
NORM_TOL, COS_TOL = 1e-5, 1e-6
DIM = 512


def parameter_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_tensor(tensor: torch.Tensor, device: torch.device) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("Ожидался тензор")
    if tensor.device != device:
        raise ValueError(f"Ожидалось устройство {device}, получено {tensor.device}")
    if (tensor.is_floating_point() or tensor.is_complex()) and tensor.dtype != torch.float32:
        raise ValueError(f"Ожидался FP32, получено {tensor.dtype}")


def check_model(model: torch.nn.Module, device: torch.device) -> None:
    check_fp32(torch)
    if any(module.training for module in model.modules()):
        raise RuntimeError("CLIP должен быть в режиме eval")
    for tensor in (*model.parameters(), *model.buffers()):
        check_tensor(tensor, device)
        if tensor.requires_grad:
            raise RuntimeError("CLIP должен быть заморожен")


def check_matrix(value: torch.Tensor, rows: int, device: torch.device) -> None:
    check_tensor(value, device)
    if value.dtype != torch.float32 or value.shape != (rows, DIM) or rows < 1:
        raise ValueError(f"Ожидалась матрица FP32 ({rows}, {DIM}), получено {value.shape}")


def reject_rows(invalid: torch.Tensor, reason: str) -> None:
    if invalid.any():
        raise ValueError(f"{reason}, строка {invalid.nonzero()[0, 0].item() + 1}")


def check_unit(value: torch.Tensor, rows: int, device: torch.device) -> float:
    check_matrix(value, rows, device)
    errors = (torch.linalg.vector_norm(value, dim=-1) - 1).abs()
    reject_rows(~torch.isfinite(errors) | (errors > NORM_TOL), "Ошибка L2-нормы")
    return errors.max().item()


def normalize(raw: torch.Tensor, rows: int, device: torch.device) -> torch.Tensor:
    check_matrix(raw, rows, device)
    norms = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    reject_rows(~torch.isfinite(norms) | (norms == 0), "Нулевая или неконечная норма проекции")
    unit = raw / norms
    check_unit(unit, rows, device)
    return unit


def check_cosine(scores: torch.Tensor) -> None:
    if not torch.isfinite(scores).all() or (scores.abs() > 1 + COS_TOL).any():
        raise ValueError("Некорректное косинусное сходство")


def deviation(
    actual: torch.Tensor, reference: torch.Tensor, atol: float | None = None, rtol: float = 0
) -> dict:
    """Максимум до округления, индексы с нуля. Без порога только диагностика."""
    if actual.shape != reference.shape or actual.ndim != 2 or not actual.numel():
        raise ValueError("Несовместимые матрицы")
    delta = (actual.double() - reference.double()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Неконечное расхождение")
    index = delta.argmax().item()
    ok = None if atol is None else bool((delta <= atol + rtol * reference.double().abs()).all())
    return {
        "max": delta.flatten()[index].item(),
        "at": divmod(index, delta.size(1)),
        "numeric_ok": ok,
    }


def compare_scores(
    reference: torch.Tensor,
    actual: torch.Tensor,
    images: tuple[str, ...],
    texts: tuple[str, ...],
    before: tuple[str, str, int],
    after: tuple[str, str, int],
    *,
    atol: float | None,
    rtol: float = 0,
) -> dict:
    """Обе матрицы уже приведены к одному составу и порядку ID."""
    for ids in (images, texts):
        if not ids or len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
            raise ValueError("Недопустимый состав ID")
    if reference.shape != (len(images), len(texts)):
        raise ValueError("Нет соответствия между матрицей и ID")
    result = deviation(actual, reference, atol, rtol)
    inversions = []
    ranks = {}
    for axis, queries, candidates, old, new in (
        ("image", images, texts, reference, actual),
        ("text", texts, images, reference.T, actual.T),
    ):
        ranks[axis] = {}
        for query, left, right in zip(queries, old.tolist(), new.tolist(), strict=True):
            orders = []
            gaps = []
            for row in (left, right):
                order = sorted(range(len(row)), key=lambda i: (-row[i], candidates[i]))
                orders.append(order)
                gaps.append(
                    min(
                        (row[a] - row[b] for a, b in zip(order, order[1:], strict=False)),
                        default=None,
                    )
                )
            ranks[axis][query] = {
                "orders": [[candidates[i] for i in order] for order in orders],
                "min_gaps": gaps,
            }
            if orders[0] == orders[1]:
                continue
            positions = [{i: j for j, i in enumerate(order, 1)} for order in orders]
            for j, a in enumerate(orders[0]):
                for b in orders[0][j + 1 :]:
                    if positions[1][a] > positions[1][b]:
                        inversions.append(
                            {
                                "axis": axis,
                                "query": query,
                                "ids": (candidates[a], candidates[b]),
                                "scores": [(r[a], r[b]) for r in (left, right)],
                                "positions": [(p[a], p[b]) for p in positions],
                                "gaps": [abs(r[a] - r[b]) for r in (left, right)],
                                "before": before,
                                "after": after,
                            }
                        )
    return dict(
        result,
        ranks=ranks,
        rank_match=not inversions,
        has_inversions=bool(inversions),
        inversions=inversions,
        acceptance_eligible=result["numeric_ok"] is not False and not inversions,
    )


def align_ids(
    ids: tuple[str, ...], expected: tuple[str, ...], *, prefix: bool = False
) -> list[int]:
    """Индексы для диагностики. Только явная проверка 128/127 допускает разницу."""
    index = {key: i for i, key in enumerate(ids)}
    if (
        not expected
        or len(set(expected)) != len(expected)
        or len(index) != len(ids)
        or not all(isinstance(i, str) and i for i in (*ids, *expected))
    ):
        raise ValueError("Недопустимый состав ID")
    if prefix:
        if len(ids) != 128 or len(expected) != 127 or ids[:-1] != expected:
            raise ValueError("Ожидался префикс 127 из 128 ID")
    elif set(index) != set(expected):
        raise ValueError("Разный состав ID")
    return [index[key] for key in expected]
