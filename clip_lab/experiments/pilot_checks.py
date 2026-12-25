"""Строгая диагностика E0. Вызывается только в run после preflight."""

import json
from dataclasses import dataclass, field
from itertools import batched

import numpy as np
from PIL import Image, ImageDraw

from clip_lab.clip_encoder import ClipSession, TextInput
from clip_lab.clip_encoder.diagnostics import Inputs, Pass, joint, separate
from clip_lab.clip_encoder.validation import align_ids, compare_scores, deviation
from clip_lab.datasets import ImageSample
from clip_lab.datasets.integrity import rgb_hash

from .pilot_plan import CONTROLS, SIZES, PilotPlan

_HASHES = (
    "0b32c97e4ad3812acf07677334d8ed029a65c012ad7c11adf782e89e67311cea",
    "8349039a7ffdb42657337daa85511f69427d94c56f30a9968eab53b38f6d3993",
    "255fd9dc9eb82e2805d397de40482f7961ba59726150157730aad406d25b31d3",
    "394375baf4a1e3417b00bdddcf7c311055939471784b4255e4b3f8008ad07a3e",
)


def controls() -> tuple[ImageSample, ...]:
    original = Image.new("RGB", (320, 256), "white")
    ImageDraw.Draw(original).ellipse((80, 48, 239, 207), fill="red")
    samples = [ImageSample("circle", np.array(original))]
    for size in SIZES:
        rgb = np.array(original.resize((size, size), Image.Resampling.BICUBIC))
        samples.extend(ImageSample(f"circle-{size}-{suffix}", rgb.copy()) for suffix in ("b", "a"))
    if tuple(rgb_hash(x.image) for x in samples) != (
        _HASHES[0],
        *(h for h in _HASHES[1:] for _ in range(2)),
    ):
        raise ValueError("RGB контрольного рисунка")
    return tuple(samples)


def _comparison(spec: dict, left: Pass, right: Pass) -> dict:
    images, texts = tuple(spec["images"]), tuple(spec["texts"])
    mode = spec["before"][0]
    deltas = {}
    if mode.startswith("logits_"):
        a, b = left.logits[mode], right.logits["manual_logits"]
    else:
        a, b = left.scores, right.scores
        if mode == "full":
            full = tuple(k for group in left.groups for k in group)
            a = a[align_ids(full, images, prefix=True)]
        for key, shape in spec["shapes"].items():
            if key.startswith("normalization_"):
                name = key.removeprefix("normalization_")
                old, new = left.values[name], left.independent[name]
            else:
                old, new = left.values[key], right.values[key]
                if mode == "full" and key.endswith("images"):
                    old = old[: len(images)]
                if mode == "joint" and key.endswith("texts") and spec["after"][0] == "batch":
                    new = new.repeat(len(left.groups), 1)
            if list(old.shape) != shape:
                raise ValueError("Форма диагностики CLIP")
            deltas[key] = deviation(new, old, spec["limits"].get(key))
    before, after = spec["before"], spec["after"]
    result = compare_scores(
        a, b, images, texts, before, after, atol=spec["atol"], rtol=spec["rtol"]
    )
    return dict(result, scores=[a.tolist(), b.tolist()], before=before, after=after, deltas=deltas)


@dataclass
class Diagnostics:
    plan: PilotPlan
    inputs: Inputs = field(default_factory=Inputs)
    cpu: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    batches: dict = field(default_factory=dict)

    def evaluate(self, session: ClipSession, device: str, train: tuple) -> None:
        specs = json.loads(self.plan.comparisons)
        items = controls()
        texts = tuple(TextInput(*r) for r in CONTROLS)
        size = self.plan.batch_size
        full = None
        for group, images in (
            ("original", items[:1]),
            ("copies", items[1:]),
            ("full", train),
            ("tail", train[:-1]),
        ):
            expected = tuple(specs[f"{group}.{device}.single"]["images"])
            if tuple(s.sample_id for s in images) != expected:
                raise ValueError("Оси проверки CLIP")
            modes = {}
            for mode in ("single", "joint", "batch", "reverse"):
                if mode == "joint":
                    result = joint(session, images, texts, size, self.inputs)
                else:
                    result = separate(
                        session,
                        images,
                        texts,
                        size,
                        self.inputs,
                        single=mode == "single",
                        reverse=mode == "reverse",
                        learn=device == "cpu" and mode == "single",
                    )
                order = expected[::-1] if mode == "reverse" else expected
                if result.groups != tuple(batched(order, 1 if mode == "single" else size)):
                    raise ValueError("Фактические пакеты CLIP")
                modes[mode] = result
                if device == "cpu":
                    self.cpu[group, mode] = result
                else:
                    name = f"{group}.devices.{mode}"
                    self.results[name] = _comparison(
                        specs[name], self.cpu.pop((group, mode)), result
                    )
            if group == "original":
                if [int(self.inputs.tokens[t.text_id][1].sum()) for t in texts] != [9, 5, 9]:
                    raise ValueError("Длины строк Э1.2")
            if group == "full":
                full = modes["batch"]
                self.batches["ids"] = full.groups
            if group == "tail":
                modes["common"] = full
                self.batches["tail_ids"] = modes["batch"].groups
            for mode in ("single", "joint", "reverse", "common", "logits_image", "logits_text"):
                if mode == "common" and group != "tail":
                    continue
                name = f"{group}.{device}.{mode}"
                left, right = (
                    (modes["joint"], modes["joint"])
                    if mode.startswith("logits_")
                    else (modes[mode], modes["batch"])
                )
                self.results[name] = _comparison(specs[name], left, right)
