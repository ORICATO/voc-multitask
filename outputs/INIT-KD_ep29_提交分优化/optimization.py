"""Fixed INIT-KD weight edits and single-change joint-rule candidates."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

import torch
import torch.nn.functional as F


BIAS_KEY = "heads.segmentation.classifier.bias"
SCALE_KEY = "heads.detection.scales"
STRIDES = (8, 16, 32, 64, 128)
SCALE_DELTA = (
    -0.028867803514003754,
    -0.03222152218222618,
    -0.02652071975171566,
    -0.017720654606819153,
    0.0020015800837427378,
)
RECIPE = {"cls": "box_and_mask", "det": "box_mask", "seg": "image_and_box"}


@dataclass(frozen=True)
class Edit:
    name: str
    background_delta: float = 0.0
    scales: bool = False


@dataclass(frozen=True)
class Joint:
    name: str = "fixed"
    direct: float = 0.75
    supported: float = 0.40
    support: float = 0.10
    floor: float = 0.65

    @property
    def values(self):
        return (self.direct, self.supported, self.support, self.floor)


EDITS = (
    Edit("original"),
    Edit("background_minus_1", background_delta=-1.0),
    Edit("fcos_five_scales", scales=True),
    Edit("background_minus_1_and_fcos_five_scales", background_delta=-1.0, scales=True),
)
FIXED = Joint()
JOINTS = (FIXED,) + tuple(
    replace(FIXED, name=f"{field}_{int(round(value * 100)):02d}", **{field: value})
    for field, values in (
        ("direct", (0.70, 0.80)),
        ("supported", (0.35, 0.45)),
        ("support", (0.05, 0.15)),
        ("floor", (0.75, 0.85)),
    )
    for value in values
)


def edited_state(state, edit):
    bias, scales = state[BIAS_KEY], state[SCALE_KEY]
    if bias.shape != (21,) or scales.shape != (len(STRIDES),):
        raise ValueError("Unexpected student segmentation bias or FCOS scale shape")
    if not bool(torch.isfinite(bias).all() and torch.isfinite(scales).all()):
        raise ValueError("Student edit parameters must be finite")
    updated = dict(state)
    if edit.background_delta:
        updated[BIAS_KEY] = bias.clone()
        updated[BIAS_KEY][0] += edit.background_delta
    if edit.scales:
        updated[SCALE_KEY] = scales + scales.new_tensor(SCALE_DELTA)
    if not bool((updated[SCALE_KEY] > 0).all()):
        raise ValueError("FCOS regression scales must remain positive")
    return updated


def replay_distances(raw_levels, scales):
    return tuple(
        F.softplus(raw.float() * scale.float()).clamp_min(1e-6) * stride
        for raw, scale, stride in zip(raw_levels, scales, STRIDES, strict=True)
    )


def score_joint(context, thresholds, plant_index):
    supported = context.per_class_max(context.scores * (context.support >= thresholds.support))
    present = (context.p >= 0.50) | (context.det_max >= thresholds.direct)
    present |= supported >= thresholds.supported
    present[plant_index] = (context.p[plant_index] >= 0.50) | (context.det_max[plant_index] >= 0.50)
    reliability = (4 * context.support).clamp(max=1).sqrt()
    scores = context.scores * (thresholds.floor + (1 - thresholds.floor) * reliability)
    return present, scores


def effective_joint_digest(rule, source_hash, operator_hash):
    payload = {"recipe": RECIPE, "thresholds": asdict(rule), "course_rules": source_hash,
               "threshold_operator": operator_hash}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def choose_on_development(scores):
    for value in scores.values():
        if not math.isfinite(value):
            raise ValueError("All development scores must be finite")

    def rank(candidate):
        edit, rule = candidate
        edits = int(bool(edit.background_delta)) + int(edit.scales)
        return (-scores[candidate], edits, rule != FIXED, edit.name, rule.name)

    return min(scores, key=rank)


def meets_release_gate(hold, hold_baseline, full, full_baseline, archive_baseline):
    return hold > hold_baseline and full > max(full_baseline, archive_baseline)
