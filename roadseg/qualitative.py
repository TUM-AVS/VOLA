"""Qualitative panel rendering and history synthesis for training exports."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from roadseg.constants import PALETTE
from roadseg.messages import build_llm_routed_message
from roadseg.modeling import (
    forward_vlm_with_features_and_logits,
    prepare_model_inputs,
    resolve_model_runtime_device,
)
from roadseg.rank_heads import soft_rank

if TYPE_CHECKING:
    from roadseg.data import RoadDataset


def compute_export_epochs(start_epoch: int, effective_epochs: int, qualitative_every: int) -> list[int]:
    """Plan qualitative export epochs, always including the final epoch."""
    if effective_epochs <= 0:
        return []
    first_epoch = int(start_epoch) + 1
    final_epoch = int(start_epoch) + int(effective_epochs)
    epochs = [epoch for epoch in range(first_epoch, final_epoch + 1) if epoch % int(qualitative_every) == 0]
    if final_epoch not in epochs:
        epochs.append(final_epoch)
    return epochs


def _to_numpy_2d(mask: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert tensor/array masks into a 2D NumPy array."""
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape={arr.shape}")
    return arr


def _to_seg_rgb(seg: np.ndarray | torch.Tensor) -> Image.Image:
    """Render class-index segmentation with the shared palette."""
    seg_arr = _to_numpy_2d(seg).astype(np.int64)
    seg_arr = np.clip(seg_arr, 0, len(PALETTE) - 1)
    color = np.zeros((*seg_arr.shape, 3), dtype=np.uint8)
    for class_idx, rgb in enumerate(PALETTE):
        color[seg_arr == class_idx] = rgb
    return Image.fromarray(color, mode="RGB")


# ColorBrewer RdYlGn 11-step anchors (low=red, mid=yellow, high=green).
_RDYLGN_ANCHORS = np.array(
    [
        [165, 0, 38],
        [215, 48, 39],
        [244, 109, 67],
        [253, 174, 97],
        [254, 224, 139],
        [255, 255, 191],
        [217, 239, 139],
        [166, 217, 106],
        [102, 189, 99],
        [26, 152, 80],
        [0, 104, 55],
    ],
    dtype=np.float32,
)


def _apply_rdylgn(t: np.ndarray, reverse: bool = False) -> np.ndarray:
    """Linear interpolation across RdYlGn anchors. t in [0, 1] -> uint8 RGB."""
    if reverse:
        t = 1.0 - t
    n = _RDYLGN_ANCHORS.shape[0]
    pos = t * (n - 1)
    lo = np.clip(np.floor(pos).astype(np.int64), 0, n - 1)
    hi = np.clip(lo + 1, 0, n - 1)
    frac = (pos - lo).astype(np.float32)[..., None]
    rgb = _RDYLGN_ANCHORS[lo] * (1.0 - frac) + _RDYLGN_ANCHORS[hi] * frac
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def _to_axis_rgb(
    scalar_field,
    value_range: tuple[float, float] = (-1.0, 1.0),
    reverse: bool = False,
) -> Image.Image:
    """Render an axis scalar with RdYlGn, where the high end of ``value_range`` is green.

    For drivability (high rank = more drivable = good), pass the natural range
    and leave ``reverse=False`` → high values render green. For vulnerability
    (high rank = more vulnerable = bad), pass ``reverse=True`` so the same
    "green = safe for ego, red = dangerous" reading applies on both panels.
    """
    lo, hi = float(value_range[0]), float(value_range[1])
    if hi <= lo:
        raise ValueError(f"value_range must have hi > lo; got ({lo}, {hi})")
    arr = _to_numpy_2d(scalar_field).astype(np.float32)
    t = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return Image.fromarray(_apply_rdylgn(t, reverse=reverse), mode="RGB")


def _to_consequence_composite(
    s_driv,
    s_vuln,
    driv_range: tuple[float, float] = (-1.0, 1.0),
    vuln_range: tuple[float, float] = (-1.0, 1.0),
) -> Image.Image:
    """2D color encoding: RGB = (t_vuln, t_driv, 0). Each axis normalized to its own range.

    High drivability -> green; high vulnerability -> red; both high -> yellow.
    """
    d_lo, d_hi = float(driv_range[0]), float(driv_range[1])
    v_lo, v_hi = float(vuln_range[0]), float(vuln_range[1])
    if d_hi <= d_lo or v_hi <= v_lo:
        raise ValueError(f"axis ranges must have hi > lo; got driv={driv_range}, vuln={vuln_range}")
    arr_driv = _to_numpy_2d(s_driv).astype(np.float32)
    arr_vuln = _to_numpy_2d(s_vuln).astype(np.float32)
    t_driv = np.clip((arr_driv - d_lo) / (d_hi - d_lo), 0.0, 1.0)
    t_vuln = np.clip((arr_vuln - v_lo) / (v_hi - v_lo), 0.0, 1.0)
    r = (t_vuln * 255.0).astype(np.uint8)
    g = (t_driv * 255.0).astype(np.uint8)
    b = np.zeros_like(r)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def build_qualitative_panel(
    image,
    gt_seg,
    axis_maps,
    axis_names,
    axis_ranges,
    high_is_good,
) -> Image.Image:
    """Build one qualitative panel: image, optional gt_seg, then one tile per axis.

    Each axis gets a 1-D RdYlGn tile labelled with its name. ``axis_ranges`` are
    the expected ``(lo, hi)`` for each axis — ``(0, K_i - 1)`` for the CORN
    expected-rank head, ``(-1, 1)`` for the scalar cosine head. A tile renders
    green at its "good" end: when ``high_is_good[i]`` is False the colormap is
    reversed so high values read red. The 2-D drivability/vulnerability joint
    composite is appended only for the exact ``("driv", "vul")`` pair.

    ``gt_seg`` may be ``None``, in which case its tile is dropped.
    """
    image_rgb = image.convert("RGB")

    tiles = [("image", image_rgb)]
    if gt_seg is not None:
        tiles.append(("gt_seg", _to_seg_rgb(gt_seg)))
    for m, name, r, good in zip(axis_maps, axis_names, axis_ranges, high_is_good):
        tiles.append((name, _to_axis_rgb(m, value_range=r, reverse=not good)))

    if tuple(axis_names) == ("driv", "vul"):
        driv_range, vuln_range = axis_ranges[0], axis_ranges[1]
        composite_rgb = _to_consequence_composite(
            axis_maps[0], axis_maps[1], driv_range=driv_range, vuln_range=vuln_range
        )
        tiles.append(("consequence", composite_rgb))

    n_tiles = len(tiles)
    margin = 10
    title_h = 20
    cols = min(3, n_tiles)
    rows = (n_tiles + cols - 1) // cols
    tile_w, tile_h = image_rgb.size
    canvas_w = cols * tile_w + (cols + 1) * margin
    canvas_h = rows * (tile_h + title_h) + (rows + 1) * margin
    canvas = Image.new("RGB", (canvas_w, canvas_h), color="white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (label, tile) in enumerate(tiles):
        row = idx // cols
        col = idx % cols
        x = margin + col * (tile_w + margin)
        y = margin + row * (tile_h + title_h + margin)
        draw.text((x, y), label, fill=(0, 0, 0), font=font)
        canvas.paste(tile.resize((tile_w, tile_h), resample=Image.NEAREST), (x, y + title_h))

    return canvas


class QualitativeHistoryWriter:
    """Write per-epoch qualitative panels, then synthesize history sheets."""

    def __init__(self, save_dir, selected_filenames, export_epochs, run_id: str | None = None):
        self.save_dir = Path(save_dir)
        self.qualitative_tmp_root_dir = self.save_dir / "qualitative_tmp"
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        self.qualitative_tmp_dir = self.qualitative_tmp_root_dir / self.run_id
        self.qualitative_dir = self.save_dir / "qualitative"
        self.selected_filenames = [str(name) for name in selected_filenames]
        self.selected_stems = [Path(name).stem for name in self.selected_filenames]
        self.export_epochs = [int(epoch) for epoch in export_epochs]
        self.export_epoch_set = set(self.export_epochs)

    def write_epoch_panel(self, filename_stem, epoch, panel) -> Path:
        """Write one sample panel for one epoch under qualitative_tmp."""
        epoch_dir = self.qualitative_tmp_dir / f"epoch_{int(epoch):03d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        panel_path = epoch_dir / f"{filename_stem}_qualitative.png"
        panel.convert("RGB").save(panel_path)
        return panel_path

    def _build_history_sheet(self, stem: str) -> tuple[list[int], Path | None]:
        """Compose all epoch panels for one sample into a single horizontal sheet."""
        epoch_dirs = sorted(path for path in self.qualitative_tmp_dir.glob("epoch_*") if path.is_dir())
        panels: list[tuple[int, Image.Image]] = []
        for epoch_dir in epoch_dirs:
            try:
                epoch_num = int(epoch_dir.name.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            if self.export_epoch_set and epoch_num not in self.export_epoch_set:
                continue
            panel_path = epoch_dir / f"{stem}_qualitative.png"
            if panel_path.exists():
                panels.append((epoch_num, Image.open(panel_path).convert("RGB")))

        if not panels:
            return [], None

        margin = 12
        title_h = 20
        panel_w, panel_h = panels[0][1].size
        canvas_w = panel_w * len(panels) + margin * (len(panels) + 1)
        canvas_h = panel_h + title_h + margin * 2
        canvas = Image.new("RGB", (canvas_w, canvas_h), color="white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        x = margin
        used_epochs: list[int] = []
        for epoch_num, panel in panels:
            used_epochs.append(epoch_num)
            draw.text((x, margin), f"epoch_{epoch_num:03d}", fill=(0, 0, 0), font=font)
            canvas.paste(panel, (x, margin + title_h))
            x += panel_w + margin

        self.qualitative_dir.mkdir(parents=True, exist_ok=True)
        sheet_path = self.qualitative_dir / f"{stem}_history.png"
        canvas.save(sheet_path)
        return used_epochs, sheet_path

    def _build_master_history(self, history_sheet_paths: list[Path]) -> Path:
        """Stack per-sample history sheets vertically into one master image."""
        loaded = [Image.open(path).convert("RGB") for path in history_sheet_paths]
        max_width = max(img.width for img in loaded)
        margin = 12
        title_h = 18
        total_height = margin
        for img in loaded:
            total_height += title_h + img.height + margin

        canvas = Image.new("RGB", (max_width + margin * 2, total_height), color="white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        y = margin
        for sheet_path, image in zip(history_sheet_paths, loaded):
            draw.text((margin, y), sheet_path.stem, fill=(0, 0, 0), font=font)
            y += title_h
            canvas.paste(image, (margin, y))
            y += image.height + margin

        master_path = self.qualitative_dir / "qualitative_history_all.png"
        canvas.save(master_path)
        return master_path

    def finalize(self) -> None:
        """Synthesize history sheets + manifest and remove temp panels on success."""
        self.qualitative_dir.mkdir(parents=True, exist_ok=True)

        manifest_payload: dict[str, object] = {
            "selected_filenames": self.selected_filenames,
            "export_epochs": self.export_epochs,
            "run_id": self.run_id,
            "history_sheets": [],
        }

        history_sheet_paths: list[Path] = []
        for stem in self.selected_stems:
            used_epochs, sheet_path = self._build_history_sheet(stem)
            if not used_epochs or sheet_path is None:
                continue
            history_sheet_paths.append(sheet_path)
            manifest_payload["history_sheets"].append(
                {
                    "stem": stem,
                    "sheet_path": str(sheet_path.relative_to(self.save_dir)),
                    "epochs": used_epochs,
                }
            )

        master_history_path: str | None = None
        if history_sheet_paths:
            master_history_path = str(self._build_master_history(history_sheet_paths).relative_to(self.save_dir))
        manifest_payload["master_history_path"] = master_history_path

        manifest_path = self.qualitative_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

        if self.qualitative_tmp_dir.exists():
            shutil.rmtree(self.qualitative_tmp_dir)
        if self.qualitative_tmp_root_dir.exists() and not any(self.qualitative_tmp_root_dir.iterdir()):
            self.qualitative_tmp_root_dir.rmdir()


def run_llm_as_repr_inference(
    *,
    model,
    tokenizer,
    decoder,
    image: Image.Image,
) -> list[np.ndarray]:
    """Run the llm_as_repr forward path on one PIL image.

    Returns one rank map per axis (in ``decoder.axis_names`` order) as NumPy
    arrays at image resolution.
    """
    from roadseg.attributes import AttributeSchema
    from roadseg.decoder_utils import identify_image_token_positions
    from roadseg.modeling import resolve_spatial_merge_size
    from torchvision.transforms.functional import to_tensor

    device = resolve_model_runtime_device(model)
    schema = AttributeSchema(
        names=tuple(decoder.axis_names),
        questions=tuple(decoder.questions),
        k_per_axis=tuple(decoder.k_per_axis),
        high_is_good=tuple(decoder.high_is_good),
    )
    inputs = prepare_model_inputs(
        tokenizer,
        build_llm_routed_message(image, schema),
        device,
    )
    image_tensor = to_tensor(image).unsqueeze(0).to(device=device, dtype=torch.float32)
    spatial_merge_size = resolve_spatial_merge_size(model)
    image_token_id = int(
        getattr(tokenizer, "image_token_id", None)
        or tokenizer.convert_tokens_to_ids("<|image_pad|>")
    )
    with torch.no_grad():
        _vision_features, last_hidden, _ = forward_vlm_with_features_and_logits(
            model, inputs, no_grad=True,
        )
        image_token_positions = identify_image_token_positions(
            input_ids=inputs["input_ids"].detach().cpu(),
            image_grid_thw=inputs["image_grid_thw"].detach().cpu(),
            image_token_id=image_token_id,
            spatial_merge_size=spatial_merge_size,
        )
        out = decoder(
            last_hidden=last_hidden,
            image_grid_thw=inputs["image_grid_thw"],
            image_token_positions=image_token_positions,
            image=image_tensor,
            spatial_merge_size=spatial_merge_size,
        )

    head_type = getattr(decoder, "head_type", "corn")
    return [
        soft_rank(out["axis_logits"][i], head_type)[0].detach().cpu().numpy()
        for i in range(len(out["axis_logits"]))
    ]


def llm_as_repr_axis_ranges(decoder) -> list[tuple[float, float]]:
    """Axis colormap ranges for the llm_as_repr decoder (one per axis)."""
    return [(0.0, float(k - 1)) for k in decoder.k_per_axis]


class LLMRoutedQualitativeHistoryWriter(QualitativeHistoryWriter):
    """Per-epoch qualitative panels for the llm_as_repr decoder, multi-source.

    Supports a mapping ``sources = {source_name: dataset}`` so panels can be
    drawn from val / test / OOD in one writer. The W&B key is keyed by
    ``qualitative/{source}/{stem}``.
    """

    def __init__(
        self,
        save_dir,
        sample_specs: list[tuple[str, str]],
        sources: dict[str, "Dataset"],
        export_epochs,
        run_id: str | None = None,
    ):
        # Synthesize selected_filenames as "source__filename" for downstream history.
        selected_filenames = [f"{src}__{fn}" for src, fn in sample_specs]
        super().__init__(
            save_dir=save_dir,
            selected_filenames=selected_filenames,
            export_epochs=export_epochs,
            run_id=run_id,
        )
        self.sample_specs = list(sample_specs)
        self.sources = dict(sources)

    def export_epoch_samples(
        self,
        model,
        tokenizer,
        decoder,
        dataset=None,  # accepted for backward compat; ignored in multi-source mode
        epoch: int = 0,
    ) -> list[tuple[str, Image.Image]]:
        rendered: list[tuple[str, Image.Image]] = []
        if self.export_epoch_set and int(epoch) not in self.export_epoch_set:
            return rendered
        run_inference = run_llm_as_repr_inference
        try:
            model.eval()
            decoder.eval()
            axis_ranges = llm_as_repr_axis_ranges(decoder)
            for source_name, filename in self.sample_specs:
                ds = self.sources[source_name]
                filename_to_idx = {name: idx for idx, name in enumerate(ds.files)}
                sample_idx = filename_to_idx.get(filename)
                if sample_idx is None:
                    continue
                sample = ds[sample_idx]
                image = Image.open(
                    os.path.join(ds.img_dir, sample["filename"])
                ).convert("RGB")
                axis_maps = run_inference(
                    model=model, tokenizer=tokenizer, decoder=decoder,
                    image=image,
                )
                stem = f"{source_name}__{Path(sample['filename']).stem}"
                panel = build_qualitative_panel(
                    image=image,
                    gt_seg=None,
                    axis_maps=axis_maps,
                    axis_names=list(decoder.axis_names),
                    axis_ranges=axis_ranges,
                    high_is_good=list(decoder.high_is_good),
                )
                self.write_epoch_panel(stem, epoch=epoch, panel=panel)
                rendered.append((stem, panel))
        finally:
            model.train()
            decoder.train()
        return rendered
