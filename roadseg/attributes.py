"""Attribute schema: the set of attributes is discovered from dataset folders.

Each attribute is a subfolder of the attributes root; its per-pixel masks store
the rank directly (0..K-1). There is no class->rank table.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

IGNORE_INDEX: int = -1
IGNORE_PNG_VALUE: int = 255  # written into rotated corners by augmentation

# Per-rank base-rate JSON shipped next to this module (resolved off __file__ so
# it loads regardless of the working directory).
_DEFAULT_FREQ_PATH = os.path.join(os.path.dirname(__file__), "train_class_freq.json")


@dataclass(frozen=True)
class AttributeSchema:
    names: tuple[str, ...]
    questions: tuple[str, ...]
    k_per_axis: tuple[int, ...]
    high_is_good: tuple[bool, ...]
    class_names: tuple[str, ...] | None = None

    @property
    def num_axes(self) -> int:
        return len(self.names)


# Default question text + colormap direction for the known CARLA attributes.
DEFAULT_META: dict[str, dict] = {
    "driv": {
        "question": (
            "Drivability. How safe is it for the ego vehicle to drive across "
            "this region? Consider whether the surface supports motion, whether "
            "the path is obstructed, and whether crossing it would endanger "
            "other agents."
        ),
        "high_is_good": True,
    },
    "vul": {
        "question": (
            "Vulnerability. How harmful would a collision be for whatever "
            "occupies this region? Consider how badly the thing or person there "
            "would be damaged."
        ),
        "high_is_good": False,
    },
}


def _generic_question(name: str) -> str:
    return (
        f"{name.capitalize()}. For each region, assess its {name}. Two regions "
        f"with similar {name} should get similar answers."
    )


def _scan_max_rank(mask_dir: str) -> int:
    """Largest rank value across all PNGs in mask_dir, ignoring the 255 sentinel."""
    files = [f for f in sorted(os.listdir(mask_dir)) if f.lower().endswith(".png")]
    if not files:
        raise ValueError(f"no PNG masks in {mask_dir}")
    hi = 0
    for f in files:
        a = np.array(Image.open(os.path.join(mask_dir, f)))
        m = a[a != IGNORE_PNG_VALUE]
        if m.size:
            hi = max(hi, int(m.max()))
    return hi


def discover_attribute_schema(attributes_root: str, split: str = "train") -> AttributeSchema:
    """Build the schema from the subfolders of ``attributes_root``.

    names  = sorted subdirectory names
    K_i    = max rank value in attributes_root/<name>/<split>/*.png + 1
    meta   = attributes_root/meta.json (optional) or DEFAULT_META, else generic
    """
    if not os.path.isdir(attributes_root):
        raise ValueError(f"attributes_root not found: {attributes_root}")
    names = tuple(
        d for d in sorted(os.listdir(attributes_root))
        if os.path.isdir(os.path.join(attributes_root, d))
    )
    if not names:
        raise ValueError(f"no attribute subfolders in {attributes_root}")

    meta_path = os.path.join(attributes_root, "meta.json")
    meta: dict[str, dict] = dict(DEFAULT_META)
    if os.path.isfile(meta_path):
        with open(meta_path) as fh:
            meta.update(json.load(fh))

    questions: list[str] = []
    high: list[bool] = []
    ks: list[int] = []
    for name in names:
        split_dir = os.path.join(attributes_root, name, split)
        if not os.path.isdir(split_dir):
            raise ValueError(f"attribute {name!r} has no {split!r} split at {split_dir}")
        k = _scan_max_rank(split_dir) + 1
        if k < 2:
            raise ValueError(f"attribute {name!r} needs at least 2 ranks, got K={k}")
        ks.append(k)
        entry = meta.get(name, {})
        questions.append(entry.get("question") or _generic_question(name))
        high.append(bool(entry.get("high_is_good", True)))

    return AttributeSchema(
        names=names,
        questions=tuple(questions),
        k_per_axis=tuple(ks),
        high_is_good=tuple(high),
        class_names=None,
    )


def build_per_axis_rank_weights(
    schema: AttributeSchema,
    alpha: float = 0.5,
    cap: float = 10.0,
    freq_path: str = _DEFAULT_FREQ_PATH,
) -> dict[str, torch.Tensor]:
    """Per-axis-rank weights from the freq JSON, keyed by f'{name}_axis_freq'.

    Axes whose freq key is absent are skipped (omitted from the returned dict).
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if cap <= 0:
        raise ValueError(f"cap must be > 0, got {cap}")
    with open(freq_path) as f:
        payload = json.load(f)
    weights: dict[str, torch.Tensor] = {}
    for name in schema.names:
        key = f"{name}_axis_freq"
        if key not in payload:
            warnings.warn(f"freq key {key!r} missing; skipping reweight for axis {name!r}")
            continue
        freq = torch.tensor(payload[key], dtype=torch.float32)
        max_freq = freq.max()
        safe = freq.clone()
        zero = safe == 0
        safe[zero] = 1.0
        raw = (max_freq / safe) ** alpha
        raw[zero] = cap
        weights[name] = raw.clamp(max=cap).contiguous()
    return weights


def build_per_axis_rank_bias_prior(
    schema: AttributeSchema,
    freq_path: str = _DEFAULT_FREQ_PATH,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Per-axis-rank logit(freq) bias, keyed by f'{name}_axis_freq'; missing -> skipped."""
    with open(freq_path) as f:
        payload = json.load(f)
    out: dict[str, torch.Tensor] = {}
    for name in schema.names:
        key = f"{name}_axis_freq"
        if key not in payload:
            warnings.warn(f"freq key {key!r} missing; skipping bias prior for axis {name!r}")
            continue
        freq = torch.tensor(payload[key], dtype=torch.float32).clamp(eps, 1.0 - eps)
        out[name] = torch.log(freq / (1.0 - freq)).contiguous()
    return out
