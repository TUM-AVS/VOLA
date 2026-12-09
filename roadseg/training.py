"""Training loop, evaluation helpers, and the lightweight trainer class."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim.lr_scheduler import LambdaLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset

from roadseg.attributes import AttributeSchema, discover_attribute_schema
from roadseg.checkpoints import (
    load_checkpoint_bundle,
    optimizer_state_to_device,
    save_best_checkpoint,
    save_last_checkpoint,
)
from roadseg.config import TrainingConfig, TrainingState
from roadseg.data import RoadDataset
from roadseg.evaluation import ValidationMetrics
from roadseg.git_utils import collect_git_state, write_git_state
from roadseg.decoder_utils import identify_image_token_positions
from roadseg.llm_as_repr import compute_llm_as_repr_losses
from roadseg.modeling import (
    build_llm_as_repr_decoder,
    forward_vlm_with_features_and_logits,
    freeze_entire_vlm,
    freeze_vision_lora,
    load_model_and_tokenizer,
    prepare_model_inputs,
    resolve_model_runtime_device,
    resolve_spatial_merge_size,
)
from roadseg.monitors import gradient_norms_per_group
from roadseg.qualitative import (
    LLMRoutedQualitativeHistoryWriter,
    compute_export_epochs,
)

try:
    import wandb

    _WANDB_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environment-dependent
    wandb = None
    _WANDB_IMPORT_ERROR = exc


def seed_everything(seed: "int | None") -> None:
    """Seed python, numpy, and torch RNGs. No-op when seed is None.

    Makes weight init and data order reproducible-ish. Does NOT enable
    deterministic CUDA algorithms (perf cost + some ops have no deterministic
    kernel), so runs are not bit-exact.
    """
    if seed is None:
        return
    import random as _random
    import numpy as _np
    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    """DataLoader worker seeding for reproducible augmentation RNG.

    ``torch.initial_seed()`` is already distinct per worker (PyTorch adds
    worker_id to the base seed before this runs), so we seed numpy/random
    from it directly — the canonical worker_init_fn recipe.
    """
    import random as _random
    import numpy as _np
    worker_seed = torch.initial_seed() % (2 ** 32)
    _np.random.seed(worker_seed)
    _random.seed(worker_seed)


class RepeatedSubsetDataset(Dataset):
    """Repeat a fixed subset so tiny overfit runs still have many optimizer steps."""

    def __init__(self, base_dataset: Dataset, indices: list[int], repeat_factor: int = 1):
        if not indices:
            raise ValueError("indices must not be empty")
        if repeat_factor <= 0:
            raise ValueError("repeat_factor must be > 0")
        self.base_dataset = base_dataset
        self.indices = indices
        self.repeat_factor = repeat_factor

    def __len__(self) -> int:
        """Expose the repeated logical length."""
        return len(self.indices) * self.repeat_factor

    def __getitem__(self, idx: int):
        """Cycle through the original subset indices."""
        base_idx = self.indices[idx % len(self.indices)]
        return self.base_dataset[base_idx]


OVERFIT_REPEAT_FACTOR = 50


def _split_decay_params(
    named_params: list[tuple[str, torch.nn.Parameter]],
    *,
    split_llm_lora: bool = False,
) -> tuple[
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
]:
    """Split params into (decayed, undecayed, llm_lora_decayed).

    When ``split_llm_lora=True``, parameters whose name contains ``"lora"`` and
    does NOT contain ``"visual"`` are routed to the third bucket regardless of
    dimensionality, so they receive the LoRA-specific weight decay rather than
    the generic one. Biases / norms still skip decay entirely.
    """
    no_decay_markers = ("bias", "norm", "layernorm", "groupnorm")
    decayed: list[torch.nn.Parameter] = []
    undecayed: list[torch.nn.Parameter] = []
    llm_lora: list[torch.nn.Parameter] = []
    for name, param in named_params:
        lname = name.lower()
        is_no_decay = param.ndim < 2 or any(marker in lname for marker in no_decay_markers)
        if is_no_decay:
            undecayed.append(param)
            continue
        if split_llm_lora and ("lora" in lname) and ("visual" not in lname):
            llm_lora.append(param)
            continue
        decayed.append(param)
    return decayed, undecayed, llm_lora


def make_cosine_multiplier(eta_min_factor: float, cosine_steps: int):
    """Cosine multiplier on each group's own base_lr: 1.0 -> eta_min_factor over cosine_steps."""
    def cosine_multiplier(step: int) -> float:
        progress = min(step, cosine_steps) / cosine_steps
        return eta_min_factor + 0.5 * (1.0 - eta_min_factor) * (1.0 + math.cos(math.pi * progress))
    return cosine_multiplier


def optimizer_steps_per_epoch(micro_steps: int, grad_accum: int) -> int:
    """Optimizer steps when accumulating `grad_accum` micro-batches, flushing
    any partial last group at epoch end (ceil division)."""
    return (micro_steps + grad_accum - 1) // grad_accum


def windowed(iterable, n: int):
    """Yield consecutive lists of up to ``n`` items (the last may be shorter)."""
    buf = []
    for item in iterable:
        buf.append(item)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def coarse_window_denominators(
    window_masks,
    window_grid_thw,
    *,
    schema,
    spatial_merge_size: int,
    decoder_upsample: int,
    class_weights_per_axis=None,
    mask_conditional: bool = True,
):
    """Per-axis pooled coarse denominator ``Dc[axis] = sum_i den_coarse_i`` over a
    grad-accum window, computed WITHOUT a model forward.

    Each image's coarse map sits at ``(gh//merge * U, gw//merge * U)`` where
    ``(gh, gw)`` are the raw patch grid from ``image_grid_thw`` and ``U`` is the
    decoder upsample factor (verified by tests/test_llm_as_repr_v2.py). The
    target is nearest-downsampled to that resolution exactly as in
    ``compute_llm_as_repr_losses`` (roadseg/llm_as_repr.py).

    ``window_masks`` are the per-batch ``(B, N, H, W)`` rank targets (one tensor
    per micro-batch in the window); the per-axis rank comes straight from the
    mask channel, with validity = all axes >= 0.

    The caller passes the head's denominator masking via ``mask_conditional``:
    corn uses conditional masking (``True``), coral (strict/relaxed) counts every
    gate on every valid pixel (``False``).
    """
    import torch.nn.functional as F
    from roadseg.rank_heads import corn_denominator

    merge = max(1, int(spatial_merge_size))
    U = int(decoder_upsample)
    device = window_masks[0].device
    Dc = {name: torch.zeros((), dtype=torch.float32, device=device) for name in schema.names}

    for mask, grid in zip(window_masks, window_grid_thw):
        # One image's grid per element (batch_size=1). A multi-row grid would
        # silently pool at the first image's resolution, so fail loudly instead.
        assert grid.numel() == 3, f"expected one image's grid_thw, got {tuple(grid.shape)}"
        _, gh_patch, gw_patch = (int(x) for x in grid.flatten().tolist()[:3])
        Hc = (gh_patch // merge) * U
        Wc = (gw_patch // merge) * U
        ranks = mask.permute(0, 2, 3, 1).contiguous()  # (B,H,W,N)
        valid = (ranks >= 0).all(dim=-1)               # (B,H,W)
        for axis_idx, name in enumerate(schema.names):
            tgt = F.interpolate(
                ranks[..., axis_idx].unsqueeze(1).float(), size=(Hc, Wc), mode="nearest"
            ).squeeze(1).long()
            v = F.interpolate(
                valid.unsqueeze(1).float(), size=(Hc, Wc), mode="nearest"
            ).squeeze(1).bool()
            cw = None if class_weights_per_axis is None else class_weights_per_axis.get(name)
            Dc[name] = Dc[name] + corn_denominator(
                tgt, v, schema.k_per_axis[axis_idx], class_weights=cw, mask_conditional=mask_conditional,
            )
    return Dc


def coarse_pooled_micro_loss(
    coarse_num, point_loss, Dc, grad_accum: int,
    *, schema, mono_loss=None, mono_weight: float = 0.0,
):
    """Scalar to backward for one micro-batch under pixel-weighted coarse
    accumulation: ``sum_axis (coarse_num/Dc + point/grad_accum)`` (equal weight).

    All of ``coarse_num``/``point_loss``/``Dc`` are dicts keyed by axis name.
    ``coarse_num`` and ``point_loss`` are graph-connected; ``Dc`` is the
    (detached) pooled denominator from the pre-scan. When ``mono_loss`` is
    given (coral_relaxed), ``mono_weight*mono_loss[axis]`` is added on the
    per-micro 1/grad_accum average, matching the point term.
    """
    total = None
    for name in schema.names:
        per_axis = coarse_num[name] / Dc[name].clamp_min(1.0) + point_loss[name] / grad_accum
        if mono_loss is not None:
            per_axis = per_axis + float(mono_weight) * mono_loss[name] / grad_accum
        total = per_axis if total is None else total + per_axis
    return total


def build_optimizer_param_groups(
    model,
    decoder,
    config: TrainingConfig,
) -> list[dict]:
    """Build LR groups (VLM vs decoder) x decay groups."""
    wd = float(config.weight_decay)
    llm_lora_wd = float(config.llm_lora_weight_decay)
    model_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    decoder_named = [(n, p) for n, p in decoder.named_parameters() if p.requires_grad]
    _BB = ".guidance.encoder."   # MobileViT backbone marker (adapters lack it)
    mvit_bb = [(n, p) for n, p in decoder_named if _BB in n]
    decoder_rest = [(n, p) for n, p in decoder_named if _BB not in n]
    vlm_decay, vlm_nodecay, llm_lora_params = _split_decay_params(
        model_named, split_llm_lora=True,
    )
    # The decoder has no LoRA params; just decay vs no-decay.
    dec_decay, dec_nodecay, _ = _split_decay_params(decoder_rest, split_llm_lora=False)
    groups: list[dict] = []
    if vlm_decay:
        groups.append({"name": "vlm_decay", "params": vlm_decay, "lr": config.lr, "weight_decay": wd})
    if vlm_nodecay:
        groups.append({"name": "vlm_nodecay", "params": vlm_nodecay, "lr": config.lr, "weight_decay": 0.0})
    if llm_lora_params:
        groups.append({"name": "vlm_lora_decay", "params": llm_lora_params, "lr": config.lr, "weight_decay": llm_lora_wd})
    if dec_decay:
        groups.append({"name": "decoder_decay", "params": dec_decay, "lr": config.effective_decoder_lr, "weight_decay": wd})
    if dec_nodecay:
        groups.append({"name": "decoder_nodecay", "params": dec_nodecay, "lr": config.effective_decoder_lr, "weight_decay": 0.0})
    if mvit_bb:
        fe_lr = config.effective_decoder_lr * config.fine_encoder_lr_scale
        fe_decay, fe_nodecay, _ = _split_decay_params(mvit_bb, split_llm_lora=False)
        if fe_decay:
            groups.append({"name": "fine_encoder_decay", "params": fe_decay, "lr": fe_lr, "weight_decay": wd})
        if fe_nodecay:
            groups.append({"name": "fine_encoder_nodecay", "params": fe_nodecay, "lr": fe_lr, "weight_decay": 0.0})
    return groups


def load_optimizer_state_with_fallback(optimizer: torch.optim.Optimizer, optimizer_state: dict) -> bool:
    """Load optimizer state, but tolerate legacy param-group mismatches by keeping fresh state."""
    try:
        optimizer.load_state_dict(optimizer_state)
        return True
    except ValueError as exc:
        if "parameter group" in str(exc):
            print(f"Warning: skipping incompatible optimizer state and starting fresh: {exc}")
            return False
        raise


def _pad_pil_in_messages(messages, target_wh):
    """Replace the embedded PIL inside chat messages with a top-left-padded canvas.

    The padded canvas uses mid-gray (color=127) so post-Qwen normalization
    (mean=0.5, std=0.5) the padded region maps to ~0 (neutral).
    """
    target_w, target_h = target_wh
    out = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_content = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image":
                pil = item["image"]
                if pil.size == target_wh:
                    new_content.append(item)
                else:
                    # Per-channel gray (this PIL build does NOT broadcast a
                    # bare int across RGB channels — it paints only the first).
                    gray = (127,) * len(pil.getbands())
                    canvas = Image.new(pil.mode, target_wh, color=gray)
                    canvas.paste(pil, (0, 0))
                    new_content.append({**item, "image": canvas})
            else:
                new_content.append(item)
        out.append({**msg, "content": new_content})
    return out


def road_collate_fn(batch: list[dict]) -> dict:
    """Custom collate that keeps the chat messages as Python objects.

    Pads variable-shape samples (from per-sample scale-jitter) up to the
    batch's max (H, W) so all downstream tensors have uniform shape.
    Sentinel pad values are chosen to be ignored by every loss path
    (mask=-1 honored by valid=(target>=0); image=0.5 maps to ~0 after
    Qwen's (mean=0.5, std=0.5) normalization).

    Backward-compat at B=1: when every sample already matches the max,
    F.pad is a no-op and the output is byte-identical to today's
    torch.stack collate.
    """
    max_h = max(s["mask"].shape[-2] for s in batch)
    max_w = max(s["mask"].shape[-1] for s in batch)

    def _pad(t: torch.Tensor, *, value: float) -> torch.Tensor:
        # Top-left placement: pad bottom + right. Works for (H, W) and (C, H, W).
        h, w = t.shape[-2], t.shape[-1]
        return F.pad(t, (0, max_w - w, 0, max_h - h), mode="constant", value=value)

    # mask is now (N, H, W); _pad uses shape[-2]/[-1] so it pads H,W and leaves N intact.
    masks   = torch.stack([_pad(s["mask"],        value=-1)  for s in batch], dim=0)
    images  = torch.stack([_pad(s["image"],       value=0.5) for s in batch], dim=0)
    messages = [_pad_pil_in_messages(s["messages"], (max_w, max_h)) for s in batch]

    return {
        "messages": messages,
        "mask": masks,
        "image": images,
        "filename": [s["filename"] for s in batch],
    }


def _per_axis_macro_miou_from_accum(
    inter_sum: torch.Tensor,
    union_sum: torch.Tensor,
    target_count_per_rank: torch.Tensor,
) -> float:
    """Macro-average per-rank IoU on one axis, skipping ranks with no target pixels.

    Spec § mIoU absent-class skip.
    """
    if not (inter_sum.shape == union_sum.shape == target_count_per_rank.shape):
        raise ValueError(
            f"shape mismatch: inter {tuple(inter_sum.shape)} "
            f"vs union {tuple(union_sum.shape)} "
            f"vs target_count {tuple(target_count_per_rank.shape)}"
        )
    iou_per_rank = inter_sum.float() / union_sum.float().clamp_min(1.0)
    present = target_count_per_rank > 0
    if not present.any():
        return float("nan")
    return float(iou_per_rank[present].mean().item())


def _rank_confusion_matrix(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    valid: torch.Tensor,
    num_ranks: int,
) -> torch.Tensor:
    """Count valid rank pairs into rows=target, cols=prediction."""
    if pred.shape != tgt.shape or pred.shape != valid.shape:
        raise ValueError(
            f"shape mismatch: pred {tuple(pred.shape)} tgt {tuple(tgt.shape)} "
            f"valid {tuple(valid.shape)}"
        )
    valid_pairs = (
        valid
        & (tgt >= 0)
        & (tgt < num_ranks)
        & (pred >= 0)
        & (pred < num_ranks)
    )
    if not valid_pairs.any():
        return torch.zeros((num_ranks, num_ranks), dtype=torch.int64, device=pred.device)
    bins = (tgt[valid_pairs].long() * num_ranks + pred[valid_pairs].long()).view(-1)
    return torch.bincount(
        bins,
        minlength=num_ranks * num_ranks,
    ).reshape(num_ranks, num_ranks).to(dtype=torch.int64)


def _schema_from_decoder(decoder) -> AttributeSchema:
    """Reconstruct the AttributeSchema carried on a built decoder.

    The module-level eval helpers receive the decoder but not the trainer, so
    they read the self-describing schema fields the decoder stored at build time.
    """
    return AttributeSchema(
        names=tuple(decoder.axis_names),
        questions=tuple(decoder.questions),
        k_per_axis=tuple(decoder.k_per_axis),
        high_is_good=tuple(decoder.high_is_good),
    )


def _compute_modality_probe_miou(
    *,
    model,
    tokenizer,
    decoder,
    dataloader: DataLoader,
    config: TrainingConfig,
    modality: str,
    image_token_id: int,
    spatial_merge_size: int,
) -> float:
    """Run one full val pass with the named modality zeroed; return mean mIoU.

    Used by ``evaluate_llm_as_repr`` to implement the spec §5.3 modality
    probes (``zero_rgb`` and ``zero_coarse``). The decoder forwards the
    ``zero_modality`` kwarg to the PointRend refiner, which substitutes the
    corresponding input (RGB fine features or coarse axis logits) with a
    zeros tensor before the subdivision loop.
    """
    from roadseg.decoder_utils import identify_image_token_positions
    from roadseg.rank_heads import rank_predict

    schema = _schema_from_decoder(decoder)
    num_axes = schema.num_axes
    k_per_axis = schema.k_per_axis
    head_type = getattr(decoder, "head_type", "corn")
    model_device = resolve_model_runtime_device(model)
    inter = [
        torch.zeros(k_per_axis[a], dtype=torch.int64, device=model_device)
        for a in range(num_axes)
    ]
    union = [
        torch.zeros(k_per_axis[a], dtype=torch.int64, device=model_device)
        for a in range(num_axes)
    ]
    tgt_count = [
        torch.zeros(k_per_axis[a], dtype=torch.int64, device=model_device)
        for a in range(num_axes)
    ]

    with torch.no_grad():
        for batch in dataloader:
            inputs = prepare_model_inputs(tokenizer, batch["messages"], model_device)
            target_mask = batch["mask"].to(model_device)
            image = batch["image"].to(model_device, dtype=torch.float32)
            _, last_hidden, _ = forward_vlm_with_features_and_logits(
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
                image=image,
                spatial_merge_size=spatial_merge_size,
                zero_modality=modality,
            )

            target_rank_per_axis = target_mask.permute(0, 2, 3, 1).contiguous()
            valid = (target_rank_per_axis >= 0).all(dim=-1)
            for axis_idx in range(num_axes):
                pred = rank_predict(out["axis_logits"][axis_idx], head_type)
                tgt = target_rank_per_axis[..., axis_idx]
                if tgt.shape[-2:] != pred.shape[-2:]:
                    tgt = torch.nn.functional.interpolate(
                        tgt.unsqueeze(1).float(), size=pred.shape[-2:], mode="nearest",
                    ).squeeze(1).long()
                    valid_axis = torch.nn.functional.interpolate(
                        valid.unsqueeze(1).float(), size=pred.shape[-2:], mode="nearest",
                    ).squeeze(1).bool()
                else:
                    valid_axis = valid
                for k in range(k_per_axis[axis_idx]):
                    pk = (pred == k)
                    tk = (tgt == k)
                    vk = valid_axis
                    inter[axis_idx][k] += (pk & tk & vk).sum()
                    union[axis_idx][k] += ((pk | tk) & vk).sum()
                    tgt_count[axis_idx][k] += (tk & vk).sum()

    per_axis = [
        _per_axis_macro_miou_from_accum(inter[a], union[a], tgt_count[a])
        for a in range(num_axes)
    ]
    valids = [m for m in per_axis if not math.isnan(m)]
    return float(sum(valids) / len(valids)) if valids else float("nan")


def evaluate_llm_as_repr(
    model,
    tokenizer,
    decoder,
    dataloader: DataLoader,
    config: TrainingConfig,
    *,
    class_weights_per_axis: dict[str, torch.Tensor] | None = None,
    epoch_idx: int = 0,
) -> tuple[ValidationMetrics, dict[str, float]]:
    """Validation pass for the llm_as_repr decoder (spec 2026-05-21)."""
    from roadseg.llm_as_repr import compute_llm_as_repr_losses
    from roadseg.decoder_utils import identify_image_token_positions
    from roadseg.rank_heads import rank_predict
    from roadseg.pointrend_diagnostics import corn_axis_scalars, qualitative_panels

    schema = _schema_from_decoder(decoder)
    num_axes = schema.num_axes
    k_per_axis = schema.k_per_axis
    # CARLA-specific driv diagnostics run only when a "driv" attribute exists.
    driv_idx = schema.names.index("driv") if "driv" in schema.names else None

    model_device = resolve_model_runtime_device(model)
    model.eval()
    decoder.eval()

    corn_total_sum = 0.0
    corn_per_axis_sum = [0.0] * num_axes
    # Task A3: unweighted per-axis BCE (same rank loss, class weights dropped).
    corn_unw_total_sum = 0.0
    corn_unw_per_axis_sum = [0.0] * num_axes
    correct_per_axis = [0.0] * num_axes
    total_per_axis = [0.0] * num_axes
    batch_count = 0

    # PointRend per-axis scalar diagnostics (spec § 5.2). Running batch-sums
    # and counts; flushed to means at the end and emitted under
    # ``val/pointrend/<axis>/<scalar>`` keys.
    pointrend_scalar_sums: dict[str, float] = {}
    pointrend_scalar_counts: dict[str, int] = {}

    # Qualitative composites (spec § 5.4). Emit every 5 val epochs for at
    # most ``QUALITATIVE_BATCHES_PER_EPOCH`` batches; uses ``wandb.log`` with
    # ``commit=False`` so the panels ride along with the next ``commit=True``
    # log call from the training loop.
    QUALITATIVE_BATCHES_PER_EPOCH = 4
    emit_qualitative = (
        (epoch_idx % 5 == 0)
        and (wandb is not None)
        and (wandb.run is not None)
    )
    qualitative_logged_count = 0

    inter_per_axis = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]
    union_per_axis = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]
    target_count_per_axis = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]
    # Task A3: per-axis rank confusion matrix (rows=target, cols=prediction).
    confusion_per_axis = [
        torch.zeros(
            (k_per_axis[axis_idx], k_per_axis[axis_idx]),
            dtype=torch.int64,
            device=model_device,
        )
        for axis_idx in range(num_axes)
    ]

    # Parallel accumulators for the coarse (pre-guided-filter) prediction.
    # We bilinear-upsample the head output and score it against the same target
    # as the refined output. Difference between refined and coarse mIoU surfaces
    # whether the guided filter is contributing — Probe A.
    inter_per_axis_coarse = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]
    union_per_axis_coarse = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]
    target_count_per_axis_coarse = [
        torch.zeros(k_per_axis[axis_idx], dtype=torch.int64, device=model_device)
        for axis_idx in range(num_axes)
    ]

    # CORAL spec §4.6 monitors.
    driv_curr_total = 0      # GT driv rank 6 ("current") pixels
    driv_curr_as_opp = 0     # ... predicted as rank 1 ("opposite")
    mono_viol_sum = 0.0      # relaxed: fraction of valid px with any adjacent
    mono_viol_count = 0      #          marginal violation, averaged over batches

    # Phase-0 gate metrics — boundary/interior + tiny recall.
    from roadseg.boundary_metrics import GateMetricAccumulator, tiny_instance_update
    gate_acc = [GateMetricAccumulator(K=k_per_axis[a]) for a in range(num_axes)]
    tiny_stats: list[dict] = [{} for _ in range(num_axes)]

    spatial_merge_size = resolve_spatial_merge_size(model)
    image_token_id = int(
        getattr(tokenizer, "image_token_id", None)
        or tokenizer.convert_tokens_to_ids("<|image_pad|>")
    )

    head_type = getattr(decoder, "head_type", "corn")

    with torch.no_grad():
        for batch in dataloader:
            inputs = prepare_model_inputs(tokenizer, batch["messages"], model_device)
            target_mask = batch["mask"].to(model_device)
            image = batch["image"].to(model_device, dtype=torch.float32)
            _, last_hidden, _ = forward_vlm_with_features_and_logits(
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
                image=image,
                spatial_merge_size=spatial_merge_size,
            )
            target_rank_per_axis = target_mask.permute(0, 2, 3, 1).contiguous()
            valid = (target_rank_per_axis >= 0).all(dim=-1)
            loss_terms = compute_llm_as_repr_losses(
                axis_logits=out["axis_logits"],
                coarse_axis_logits=out["coarse_axis_logits"],
                sample_records=out["sample_records"],
                target_rank_per_axis=target_rank_per_axis,
                valid=valid,
                schema=schema,
                class_weights_per_axis=class_weights_per_axis,
                variant=config.corn_loss_variant,
                focal_gamma=config.focal_gamma,
                focal_alpha=config.focal_alpha,
                margin=config.corn_margin,
                head_type=config.head_type,
                coral_mono_weight=config.coral_mono_weight,
            )
            for axis_idx, name in enumerate(schema.names):
                corn_per_axis_sum[axis_idx] += float(loss_terms[name].detach().cpu().item())
            corn_total_sum += float(loss_terms["total"].detach().cpu().item())
            # Task A3: unweighted per-axis BCE — same rank loss with class
            # weights dropped, so it is comparable across reweight settings.
            loss_terms_unw = compute_llm_as_repr_losses(
                axis_logits=out["axis_logits"],
                coarse_axis_logits=out["coarse_axis_logits"],
                sample_records=out["sample_records"],
                target_rank_per_axis=target_rank_per_axis,
                valid=valid,
                schema=schema,
                class_weights_per_axis=None,
                variant=config.corn_loss_variant,
                focal_gamma=config.focal_gamma,
                focal_alpha=config.focal_alpha,
                margin=config.corn_margin,
                head_type=config.head_type,
                coral_mono_weight=config.coral_mono_weight,
            )
            for axis_idx, name in enumerate(schema.names):
                corn_unw_per_axis_sum[axis_idx] += float(loss_terms_unw[name].detach().cpu().item())
            corn_unw_total_sum += float(loss_terms_unw["total"].detach().cpu().item())

            for axis_idx in range(num_axes):
                pred = rank_predict(out["axis_logits"][axis_idx], head_type)
                tgt = target_rank_per_axis[..., axis_idx]
                if tgt.shape[-2:] != pred.shape[-2:]:
                    tgt = torch.nn.functional.interpolate(
                        tgt.unsqueeze(1).float(), size=pred.shape[-2:], mode="nearest",
                    ).squeeze(1).long()
                    valid_axis = torch.nn.functional.interpolate(
                        valid.unsqueeze(1).float(), size=pred.shape[-2:], mode="nearest",
                    ).squeeze(1).bool()
                else:
                    valid_axis = valid
                correct = ((pred == tgt) & valid_axis).sum()
                correct_per_axis[axis_idx] += float(correct.item())
                total_per_axis[axis_idx] += float(valid_axis.sum().item())
                # Task A3: per-axis rank confusion over valid pixels.
                confusion_per_axis[axis_idx] += _rank_confusion_matrix(
                    pred=pred,
                    tgt=tgt,
                    valid=valid_axis,
                    num_ranks=k_per_axis[axis_idx],
                )

                for k in range(k_per_axis[axis_idx]):
                    pred_k = (pred == k)
                    tgt_k = (tgt == k)
                    valid_k = valid_axis
                    inter_per_axis[axis_idx][k] += (pred_k & tgt_k & valid_k).sum()
                    union_per_axis[axis_idx][k] += ((pred_k | tgt_k) & valid_k).sum()
                    target_count_per_axis[axis_idx][k] += (tgt_k & valid_k).sum()

                if axis_idx == driv_idx:
                    curr = (tgt == 6) & valid_axis
                    driv_curr_total += int(curr.sum().item())
                    driv_curr_as_opp += int(((pred == 1) & curr).sum().item())
                if head_type == "coral_relaxed":
                    z = out["axis_logits"][axis_idx]
                    viol = (z[:, 1:] > z[:, :-1]).any(dim=1)
                    mono_viol_sum += float((viol & valid_axis).sum().item()) / max(
                        float(valid_axis.sum().item()), 1.0)
                    mono_viol_count += 1

                gate_acc[axis_idx].update(pred=pred, tgt=tgt, valid=valid_axis)
                tiny_instance_update(tiny_stats[axis_idx], pred=pred, tgt=tgt,
                                     valid=valid_axis, K=k_per_axis[axis_idx])

                # Coarse path (pre-guided-filter). Upsample head output to the
                # target resolution; tgt / valid_axis are at the same resolution
                # as the refined branch, so the same masks apply directly here.
                coarse_up = torch.nn.functional.interpolate(
                    out["coarse_axis_logits"][axis_idx],
                    size=tgt.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                pred_coarse = rank_predict(coarse_up, head_type)
                for k in range(k_per_axis[axis_idx]):
                    pred_k = (pred_coarse == k)
                    tgt_k = (tgt == k)
                    valid_k = valid_axis
                    inter_per_axis_coarse[axis_idx][k] += (pred_k & tgt_k & valid_k).sum()
                    union_per_axis_coarse[axis_idx][k] += ((pred_k | tgt_k) & valid_k).sum()
                    target_count_per_axis_coarse[axis_idx][k] += (tgt_k & valid_k).sum()

            # PointRend per-axis scalar diagnostics (spec § 5.2). Reads the
            # final-step ``point_coords`` and final-step ``point_logits``
            # captured by the refiner's ``_subdivide`` during the forward
            # above. Accumulated as sums and divided to means at the end.
            coords_per_step_per_axis = decoder.refiner._last_eval_coords_per_step_per_axis
            logits_per_axis = decoder.refiner._last_eval_logits_per_axis
            for axis_idx in range(num_axes):
                per_step = coords_per_step_per_axis[axis_idx]
                plogits = logits_per_axis[axis_idx]
                if not per_step or plogits is None:
                    continue
                scalars = corn_axis_scalars(
                    coarse_logits=out["coarse_axis_logits"][axis_idx],
                    refined_logits=out["axis_logits"][axis_idx],
                    point_coords=per_step[-1],
                    point_logits=plogits,
                    head_type=head_type,
                )
                for k, v in scalars.items():
                    key = f"val/pointrend/{schema.names[axis_idx]}/{k}"
                    pointrend_scalar_sums[key] = (
                        pointrend_scalar_sums.get(key, 0.0) + float(v)
                    )
                    pointrend_scalar_counts[key] = (
                        pointrend_scalar_counts.get(key, 0) + 1
                    )

            # Qualitative composites (spec § 5.4). First image of the first
            # ``QUALITATIVE_BATCHES_PER_EPOCH`` batches, every 5 epochs.
            if emit_qualitative and qualitative_logged_count < QUALITATIVE_BATCHES_PER_EPOCH:
                panels_log: dict[str, "wandb.Image"] = {}
                for axis_idx in range(num_axes):
                    per_step = coords_per_step_per_axis[axis_idx]
                    if not per_step:
                        continue
                    panels = qualitative_panels(
                        rgb=image[0].detach().cpu(),
                        coarse_logits=out["coarse_axis_logits"][axis_idx][0].detach().cpu(),
                        refined_logits=out["axis_logits"][axis_idx][0].detach().cpu(),
                        selected_coords_per_step=[
                            c[0].detach().cpu() for c in per_step
                        ],
                        head_type=head_type,
                    )
                    axis_name = schema.names[axis_idx]
                    panels_log[f"qualitative/{axis_name}/rgb_{qualitative_logged_count}"] = (
                        wandb.Image(panels["rgb"])
                    )
                    panels_log[f"qualitative/{axis_name}/uncertainty_{qualitative_logged_count}"] = (
                        wandb.Image(panels["uncertainty"].unsqueeze(0))
                    )
                if panels_log:
                    wandb.log(panels_log, commit=False)
                qualitative_logged_count += 1

            batch_count += 1

    # Modality probes (spec § 5.3). Two extra full val passes with one
    # refiner-input modality zeroed; mIoU is averaged across axes the same
    # way as the main pass. Run while model/decoder are still in eval mode.
    zero_rgb_miou = _compute_modality_probe_miou(
        model=model, tokenizer=tokenizer, decoder=decoder,
        dataloader=dataloader, config=config, modality="rgb",
        image_token_id=image_token_id,
        spatial_merge_size=spatial_merge_size,
    )
    zero_coarse_miou = _compute_modality_probe_miou(
        model=model, tokenizer=tokenizer, decoder=decoder,
        dataloader=dataloader, config=config, modality="coarse",
        image_token_id=image_token_id,
        spatial_merge_size=spatial_merge_size,
    )

    model.train()
    decoder.train()

    if batch_count == 0:
        raise ValueError("Validation dataloader is empty.")

    rank_acc_by_axis = {
        name: correct_per_axis[i] / max(total_per_axis[i], 1.0)
        for i, name in enumerate(schema.names)
    }
    miou_by_axis = {
        name: _per_axis_macro_miou_from_accum(
            inter_per_axis[i], union_per_axis[i], target_count_per_axis[i],
        )
        for i, name in enumerate(schema.names)
    }
    rank_loss_by_axis = {
        name: corn_per_axis_sum[i] / batch_count
        for i, name in enumerate(schema.names)
    }
    valid_axes = [m for m in miou_by_axis.values() if not math.isnan(m)]
    mean_miou = sum(valid_axes) / len(valid_axes) if valid_axes else float("nan")

    # Task A3: per-rank IoU + support + confusion, keyed by axis name. Per-rank
    # IoU is None where a rank has no target pixels (skipped in logging).
    per_rank_iou_by_axis: dict[str, list[float | None]] = {}
    support_by_axis: dict[str, list[int]] = {}
    confusion_by_axis: dict[str, list[list[int]]] = {}
    for axis_idx, axis_name in enumerate(schema.names):
        support_values = [
            int(v) for v in target_count_per_axis[axis_idx].detach().cpu().tolist()
        ]
        iou_per_rank = (
            inter_per_axis[axis_idx].float()
            / union_per_axis[axis_idx].float().clamp_min(1.0)
        )
        iou_values: list[float | None] = []
        for k, support in enumerate(support_values):
            if support > 0:
                iou_values.append(float(iou_per_rank[k].detach().cpu().item()))
            else:
                iou_values.append(None)
        support_by_axis[axis_name] = support_values
        per_rank_iou_by_axis[axis_name] = iou_values
        confusion_by_axis[axis_name] = [
            [int(v) for v in row]
            for row in confusion_per_axis[axis_idx].detach().cpu().tolist()
        ]

    # Coarse (pre-guided-filter) aggregate mIoU. Probe A: gain = refined - coarse.
    miou_coarse_by_axis = [
        _per_axis_macro_miou_from_accum(
            inter_per_axis_coarse[a], union_per_axis_coarse[a], target_count_per_axis_coarse[a],
        )
        for a in range(num_axes)
    ]
    valid_axes_coarse = [m for m in miou_coarse_by_axis if not math.isnan(m)]
    miou_coarse_mean = (
        sum(valid_axes_coarse) / len(valid_axes_coarse) if valid_axes_coarse else float("nan")
    )
    if math.isnan(mean_miou) or math.isnan(miou_coarse_mean):
        refinement_gain = float("nan")
    else:
        refinement_gain = mean_miou - miou_coarse_mean

    metrics = ValidationMetrics(
        rank_loss_total=corn_total_sum / batch_count,
        rank_loss_by_axis=rank_loss_by_axis,
        rank_acc_by_axis=rank_acc_by_axis,
        miou_by_axis=miou_by_axis,
        mean_miou=mean_miou,
        rank_loss_unweighted_total=corn_unw_total_sum / batch_count,
        rank_loss_unweighted_by_axis={
            name: corn_unw_per_axis_sum[i] / batch_count
            for i, name in enumerate(schema.names)
        },
        confusion_by_axis=confusion_by_axis,
        per_rank_iou_by_axis=per_rank_iou_by_axis,
        support_by_axis=support_by_axis,
    )
    probe_log: dict[str, float] = {
        "val/miou_coarse": miou_coarse_mean,
        "val/refinement_miou_gain": refinement_gain,
        "val/zero_rgb_miou": zero_rgb_miou,
        "val/zero_coarse_miou": zero_coarse_miou,
    }
    # CORAL spec §4.6 monitors. Setting count = 1 makes the reduction below
    # (``total / max(count, 1)``) pass the value through unchanged.
    if driv_idx is not None and driv_curr_total > 0:
        pointrend_scalar_sums["val/driv/curr_to_opp_rate"] = (
            driv_curr_as_opp / driv_curr_total)
        pointrend_scalar_counts["val/driv/curr_to_opp_rate"] = 1
    if mono_viol_count > 0:
        pointrend_scalar_sums["val/coral/mono_violation_frac"] = (
            mono_viol_sum / mono_viol_count)
        pointrend_scalar_counts["val/coral/mono_violation_frac"] = 1
    if head_type == "coral_strict":
        from roadseg.rank_heads import strict_bias_min_gap
        for axis_idx, name in enumerate(schema.names):
            gap = strict_bias_min_gap(decoder.axis_heads[axis_idx])
            pointrend_scalar_sums[f"val/coral/{name}/bias_min_gap"] = gap
            pointrend_scalar_counts[f"val/coral/{name}/bias_min_gap"] = 1
            pointrend_scalar_sums[f"val/coral/{name}/bias_ordered"] = float(gap > 0)
            pointrend_scalar_counts[f"val/coral/{name}/bias_ordered"] = 1
    # Union-convention driv mIoU (spec §4.6): ranks with union > 0, no
    # GT-present skip. CARLA-specific; only when a "driv" attribute exists.
    if driv_idx is not None:
        ious_u = inter_per_axis[driv_idx].float() / union_per_axis[driv_idx].float().clamp_min(1)
        present_u = union_per_axis[driv_idx] > 0
        if bool(present_u.any()):
            pointrend_scalar_sums["val/miou_driv_union"] = float(
                ious_u[present_u].mean().item())
            pointrend_scalar_counts["val/miou_driv_union"] = 1

    # Phase-0 gate metrics. Boundary-band / interior mIoU and
    # size-binned tiny-instance recall, per axis. NaN regions (no GT-present
    # rank) are skipped so the reduction below never propagates NaN.
    for axis_idx, name in enumerate(schema.names):
        for key, value in gate_acc[axis_idx].finalize().items():
            if math.isnan(value):
                continue
            pointrend_scalar_sums[f"val/gate/{name}/{key}"] = value
            pointrend_scalar_counts[f"val/gate/{name}/{key}"] = 1
        for bi in range(3):
            total = tiny_stats[axis_idx].get((bi, "total"), 0)
            if total:
                pointrend_scalar_sums[f"val/gate/{name}/tiny_recall_bin{bi}"] = (
                    tiny_stats[axis_idx].get((bi, "hit"), 0) / total)
                pointrend_scalar_counts[f"val/gate/{name}/tiny_recall_bin{bi}"] = 1

    # Per-axis PointRend scalar means (spec § 5.2). Keys already namespaced
    # as ``val/pointrend/<axis>/<scalar>`` when accumulated.
    for key, total in pointrend_scalar_sums.items():
        count = pointrend_scalar_counts.get(key, 0)
        probe_log[key] = total / max(count, 1)
    return metrics, probe_log


class EMAState:
    """Exponential moving average of trainable parameters across multiple modules.

    Update after each ``optimizer.step()``; swap shadow weights into the live modules
    before validation/saving via ``apply_shadow()`` and put the live weights back with
    ``restore()``.
    """

    def __init__(self, decay: float, *modules: torch.nn.Module):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = decay
        self._modules = modules
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        for key, param in self._iter_named_params():
            self.shadow[key] = param.detach().clone()

    def _iter_named_params(self):
        for i, module in enumerate(self._modules):
            for name, param in module.named_parameters():
                if param.requires_grad:
                    yield f"m{i}.{name}", param

    @torch.no_grad()
    def update(self) -> None:
        for key, param in self._iter_named_params():
            shadow = self.shadow[key]
            shadow.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_shadow(self) -> None:
        self.backup.clear()
        for key, param in self._iter_named_params():
            self.backup[key] = param.detach().clone()
            param.data.copy_(self.shadow[key])

    @torch.no_grad()
    def restore(self) -> None:
        for key, param in self._iter_named_params():
            if key in self.backup:
                param.data.copy_(self.backup[key])
        self.backup.clear()


class RoadSegTrainer:
    """Owns dataset construction, checkpoint resume, training, and validation."""

    def __init__(self, config: TrainingConfig):
        self.config = config

    def _build_dataset(
        self,
        img_dir: str,
        split: str,
        basic_augment: bool = False,
        scale_jitter: bool = False,
        scale_jitter_max: float = 1.0,
        hflip: bool = False,
        max_image_pixels: int | None = None,
    ) -> RoadDataset:
        """Create one dataset with the configured prompt and loss extras."""
        return RoadDataset(
            img_dir=img_dir,
            attributes_root=self.config.attributes_root,
            split=split,
            schema=self.schema,
            basic_augment=basic_augment,
            scale_jitter=scale_jitter,
            scale_jitter_max=scale_jitter_max,
            hflip=hflip,
            max_image_pixels=max_image_pixels,
            ablate_prompt=self.config.ablate_prompt,
        )

    def _resolve_subset_config(self) -> tuple[int | None, int, int]:
        """Translate run mode into subset selection parameters."""
        if self.config.run_mode == "overfit":
            return self.config.overfit_size, 0, OVERFIT_REPEAT_FACTOR
        if self.config.run_mode == "subset":
            # First-N samples, no repetition.
            return self.config.subset_size, 0, 1
        return None, 0, 1

    def _effective_epochs(self) -> int:
        """One-epoch debug mode still uses the real training loop."""
        if self.config.run_mode == "one_iter":
            return 1
        return self.config.epochs

    def _build_dataloaders(self):
        """Build train/val dataloaders, optionally wrapping train data in an overfit subset."""
        base_dataset = self._build_dataset(
            self.config.train_img_dir, "train",
            basic_augment=True, scale_jitter=True, hflip=self.config.hflip,
            scale_jitter_max=self.config.scale_jitter_max,
            max_image_pixels=self.config.max_image_pixels,
        )
        val_dataset = self._build_dataset(
            self.config.val_img_dir, "val",
            basic_augment=False, scale_jitter=False, hflip=False,
        )
        dataset: Dataset = base_dataset
        subset_filenames: list[str] | None = None
        subset_size, subset_start, repeat_factor = self._resolve_subset_config()

        if subset_size is not None:
            if subset_size <= 0:
                raise ValueError("subset_size must be > 0 when provided")
            subset_end = subset_start + subset_size
            if subset_end > len(base_dataset):
                raise ValueError(
                    f"Requested subset [{subset_start}, {subset_end}) exceeds dataset size {len(base_dataset)}."
                )
            subset_indices = list(range(subset_start, subset_end))
            subset_filenames = [base_dataset.files[idx] for idx in subset_indices]
            dataset = RepeatedSubsetDataset(base_dataset, subset_indices, repeat_factor=repeat_factor)

        train_generator = None
        if self.config.seed is not None:
            train_generator = torch.Generator()
            train_generator.manual_seed(self.config.seed)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=road_collate_fn,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.config.num_workers > 0,
            generator=train_generator,
            worker_init_fn=_seed_worker if self.config.seed is not None else None,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            drop_last=True,
            collate_fn=road_collate_fn,
            num_workers=self.config.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.config.num_workers > 0,
        )
        # Optional CARLA test split for per-epoch tracking (log-only).
        test_dataloader = None
        if self.config.test_img_dir:
            test_dataset = self._build_dataset(
                self.config.test_img_dir, "test",
                basic_augment=False, scale_jitter=False, hflip=False,
            )
            test_dataloader = DataLoader(
                test_dataset,
                batch_size=self.config.batch_size,
                shuffle=False,
                drop_last=True,
                collate_fn=road_collate_fn,
                num_workers=self.config.num_workers,
                pin_memory=torch.cuda.is_available(),
                persistent_workers=self.config.num_workers > 0,
            )
            print(f"TEST_SPLIT enabled: {len(test_dataset)} images from {self.config.test_img_dir}")
        return base_dataset, dataset, val_dataset, dataloader, val_dataloader, test_dataloader, subset_filenames

    def _maybe_freeze_vision(self, model) -> None:
        """Freeze vision LoRA params when the diagnostic flag is set."""
        if self.config.freeze_vlm:
            frozen_count = freeze_entire_vlm(model)
            print(f"FROZEN_VLM froze {frozen_count} parameter tensors in the entire VLM")
            return
        if self.config.freeze_vision_encoder:
            frozen_count = freeze_vision_lora(model)
            print(f"FROZEN_VISION froze {frozen_count} LoRA parameter tensors in the visual backbone")
        if self.config.freeze_llm:
            from roadseg.modeling import freeze_entire_llm
            n_frozen = freeze_entire_llm(model)
            print(f"[freeze_llm] froze {n_frozen} LLM parameters")

    def _initialize_model_stack(self, dataloader: DataLoader):
        """Either resume a saved stack or build a fresh model/tokenizer/decoder trio."""
        resume_checkpoint = None
        if self.config.resume_from is not None:
            model, tokenizer, decoder, resume_checkpoint = load_checkpoint_bundle(
                self.config.resume_from,
                max_image_pixels=self.config.max_image_pixels,
            )
            self._maybe_freeze_vision(model)
            return model, tokenizer, decoder, resume_checkpoint

        model, tokenizer = load_model_and_tokenizer(
            model_name=self.config.model_name,
            max_image_pixels=self.config.max_image_pixels,
            unfreeze_embeddings=False,
            finetune_vision_layers=self.config.finetune_vision_layers,
            truncate_llm_after_tap=self.config.truncate_llm_after_tap,
            llm_tap_ratio=self.config.llm_tap_ratio,
        )
        self._maybe_freeze_vision(model)
        model_device = resolve_model_runtime_device(model, require_cuda=True)

        # Build one batch first so the decoder can infer backbone feature dimensions.
        first_batch = next(iter(dataloader))
        first_inputs = prepare_model_inputs(tokenizer, first_batch["messages"], model_device)
        _, first_last_hidden, _ = forward_vlm_with_features_and_logits(
            model,
            first_inputs,
            no_grad=False,
        )
        decoder = build_llm_as_repr_decoder(
            model,
            schema=self.schema,
            text_dim=int(first_last_hidden.shape[-1]),
            decoder_channels=self.config.decoder_channels,
            dropout=self.config.decoder_dropout,
            head_type=self.config.head_type,
            input_mlp_mid_dim=self.config.input_mlp_mid_dim,
            rgb_skip_channels=self.config.rgb_skip_channels,
            decoder_upsample=self.config.decoder_upsample,
            fine_encoder=self.config.fine_encoder,
            fine_encoder_channels=self.config.fine_encoder_channels,
            point_head_fc_dim=self.config.point_head_fc_dim,
            point_head_num_fc=self.config.point_head_num_fc,
            coarse_pred_each_layer=self.config.coarse_pred_each_layer,
            subdivision_steps=self.config.subdivision_steps,
            points_per_step=self.config.points_per_step,
            oversample_k=self.config.oversample_k,
            importance_beta=self.config.importance_beta,
            ablate_pointrend=self.config.ablate_pointrend,
        )
        if self.config.fine_encoder == "mobilevit" and self.config.finetune_fine_encoder:
            decoder.mvit_encoder.guidance.set_trainable(True)
        return model, tokenizer, decoder, resume_checkpoint

    def _build_wandb_run(
        self,
        steps_per_epoch: int,
        total_steps: int,
        subset_filenames: list[str] | None,
        git_state: dict,
        start_epoch: int,
        best_val_miou: float | None,
    ):
        """Create a W&B run with enough config to reproduce the training recipe."""
        if not self.config.use_wandb:
            return None
        if wandb is None:
            raise RuntimeError(
                "Weights & Biases import failed. Re-run with --no-wandb or fix the environment."
            ) from _WANDB_IMPORT_ERROR
        subset_size, subset_start, repeat_factor = self._resolve_subset_config()

        run = wandb.init(
            entity=self.config.wandb_entity,
            project=self.config.wandb_project,
            config={
                "epochs": self._effective_epochs(),
                "batch_size": self.config.batch_size,
                "lr": self.config.lr,
                "log_every": self.config.log_every,
                "run_mode": self.config.run_mode,
                "overfit_size": self.config.overfit_size,
                "config_subset_size": self.config.subset_size,
                "num_workers": self.config.num_workers,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "model_name": self.config.model_name,
                "subset_size": subset_size,
                "subset_start": subset_start,
                "repeat_factor": repeat_factor,
                "subset_filenames": subset_filenames,
                "train_img_dir": self.config.train_img_dir,
                "val_img_dir": self.config.val_img_dir,
                "attributes_root": self.config.attributes_root,
                "grad_clip_norm": self.config.grad_clip_norm,
                "warmup_fraction": self.config.warmup_fraction,
                "lr_schedule": self.config.lr_schedule,
                "resume_from": self.config.resume_from,
                "git_commit": git_state.get("commit"),
                "git_branch": git_state.get("branch"),
                "git_is_dirty": git_state.get("is_dirty"),
                "git_repo_root": git_state.get("repo_root"),
                "git_auto_commit_enabled": self.config.wandb_auto_commit,
                "git_auto_commit_created": git_state.get("auto_commit_created"),
                "git_auto_commit_message": git_state.get("auto_commit_message"),
                "git_error": git_state.get("error"),
                "git_state_file": str(Path(self.config.save_dir) / "git_state.json"),
                "freeze_vision_encoder": self.config.freeze_vision_encoder,
                "freeze_vlm": self.config.freeze_vlm,
                "hflip": self.config.hflip,
                "weight_decay": self.config.weight_decay,
                "decoder_dropout": self.config.decoder_dropout,
                "ema_decay": self.config.ema_decay,
            },
        )
        if git_state.get("status") is not None:
            run.summary["git_status"] = git_state["status"]
        if git_state.get("error") is not None:
            run.summary["git_error"] = git_state["error"]
        return run

    def _log_static_config(
        self,
        steps_per_epoch: int,
        total_steps: int,
        subset_filenames: list[str] | None,
        state: TrainingState,
    ) -> None:
        """Print the static training configuration once at startup."""
        subset_size, subset_start, repeat_factor = self._resolve_subset_config()
        print(
            f"TRAIN_CONFIG epochs={self._effective_epochs()} batch_size={self.config.batch_size} "
            f"steps_per_epoch={steps_per_epoch} total_steps={total_steps} "
            f"log_every={self.config.log_every} run_mode={self.config.run_mode} "
            f"num_workers={self.config.num_workers} subset_size={subset_size} "
            f"subset_start={subset_start} repeat_factor={repeat_factor}"
        )
        print(
            f"DATA_CONFIG train_img_dir={self.config.train_img_dir} "
            f"val_img_dir={self.config.val_img_dir} attributes_root={self.config.attributes_root}"
        )
        print(
            f"OPTIM_CONFIG grad_clip_norm={self.config.grad_clip_norm} "
            f"warmup_fraction={self.config.warmup_fraction}"
        )
        print("SEG_LOSS_CONFIG region=jaccard")
        if self.config.resume_from is not None:
            print(
                f"RESUME_CONFIG checkpoint={self.config.resume_from} start_epoch={state.completed_epochs} "
                f"start_global_step={state.global_step} "
                f"best_val_miou={state.best_val_miou}"
            )
        if subset_filenames is not None:
            print(f"TRAIN_SUBSET files={subset_filenames}")

    def run(self) -> None:
        """Execute the selected training mode from startup through checkpoint save."""
        self.config.validate()
        seed_everything(self.config.seed)

        # Discover the attribute set from the dataset folders once; every dataset
        # and the decoder are built against this single schema.
        self.schema = discover_attribute_schema(self.config.attributes_root, split="train")

        base_dataset, _, val_dataset, dataloader, val_dataloader, test_dataloader, subset_filenames = self._build_dataloaders()

        steps_per_epoch = len(dataloader)
        effective_epochs = self._effective_epochs()
        opt_steps_per_epoch = optimizer_steps_per_epoch(steps_per_epoch, self.config.grad_accum)
        additional_steps = opt_steps_per_epoch * effective_epochs

        model, tokenizer, decoder, resume_checkpoint = self._initialize_model_stack(dataloader)
        model_device = resolve_model_runtime_device(model, require_cuda=True)

        # Build per-axis-rank class weights once (spec § CORN reweighting).
        if self.config.corn_class_reweight:
            from roadseg.attributes import build_per_axis_rank_weights
            class_weights_per_axis = build_per_axis_rank_weights(
                self.schema,
                alpha=self.config.corn_reweight_alpha,
                cap=self.config.corn_reweight_cap,
            )
            # Move to model device.
            class_weights_per_axis = {
                k: v.to(model_device) for k, v in class_weights_per_axis.items()
            }
        else:
            class_weights_per_axis = None

        trainable_params = [
            param for param in (
                list(model.parameters())
                + list(decoder.parameters())
            )
            if param.requires_grad
        ]
        optimizer = torch.optim.AdamW(
            build_optimizer_param_groups(model, decoder, self.config)
        )
        print(
            "DECODER_SHAPES "
            f"{decoder.shape_report()} decoder_lr={self.config.effective_decoder_lr:.2e} "
            f"vlm_lr={self.config.lr:.2e}"
        )

        checkpoint_state = TrainingState.from_dict(
            resume_checkpoint.get("training_state") if resume_checkpoint is not None else None
        )
        if resume_checkpoint is not None and "optimizer_state" in resume_checkpoint:
            # Resume optimizer moments so a restarted run keeps similar dynamics.
            loaded_state = load_optimizer_state_with_fallback(optimizer, resume_checkpoint["optimizer_state"])
            if loaded_state:
                optimizer_state_to_device(optimizer, model_device)
            # Re-pin LRs by group name (positional indexing was a pre-existing
            # bug that mis-set vlm_nodecay to decoder_lr).
            for group in optimizer.param_groups:
                name = group.get("name", "")
                if name.startswith("vlm"):
                    group["lr"] = self.config.lr
                elif name.startswith("decoder"):
                    group["lr"] = self.config.effective_decoder_lr

        start_epoch = checkpoint_state.completed_epochs
        global_step = checkpoint_state.global_step
        if global_step == 0 and start_epoch > 0:
            global_step = start_epoch * opt_steps_per_epoch

        best_val_miou = checkpoint_state.best_val_miou
        if best_val_miou is not None and best_val_miou > 1.0:
            print(
                f"BEST_VAL_MIOU_LEGACY: resumed value {best_val_miou:.4f} > 1.0 "
                "looks like a corn_loss from before the criterion swap; will be "
                "overwritten on first val pass under the new mean_miou criterion."
            )
            best_val_miou = None  # force the next val to set the new criterion

        total_steps = global_step + additional_steps
        import random
        import os
        from roadseg.data import OODImageOnlyDataset

        # Build the test split dataset (mirror RoadDataset).
        try:
            test_img_dir = self.config.val_img_dir.replace("/val", "/test")
            test_dataset = RoadDataset(
                img_dir=test_img_dir, attributes_root=self.config.attributes_root,
                split="test", schema=self.schema,
                basic_augment=False, scale_jitter=False, hflip=False,
                ablate_prompt=self.config.ablate_prompt,
            )
            test_available = True
        except FileNotFoundError:
            print(f"QUALITATIVE_WARN test split not found at {test_img_dir}; will skip test panels")
            test_dataset = None
            test_available = False

        ood_available = os.path.isdir(self.config.ood_image_dir)
        if ood_available:
            ood_dataset = OODImageOnlyDataset(
                img_dir=self.config.ood_image_dir,
                num_axes=self.schema.num_axes,
            )
            ood_dataset.set_schema(self.schema)
        else:
            print(f"QUALITATIVE_WARN OOD dir not found at {self.config.ood_image_dir}; will skip OOD panels")
            ood_dataset = None

        rng = random.Random(hash(("qualitative", self.config.save_dir)) & 0xFFFFFFFF)
        sample_specs: list[tuple[str, str]] = []
        sources: dict[str, "Dataset"] = {}
        for fn in rng.sample(val_dataset.files, min(2, len(val_dataset.files))):
            sample_specs.append(("val", fn))
        sources["val"] = val_dataset
        if test_available:
            for fn in rng.sample(test_dataset.files, min(2, len(test_dataset.files))):
                sample_specs.append(("test", fn))
            sources["test"] = test_dataset
        if ood_available:
            for fn in rng.sample(ood_dataset.files, min(2, len(ood_dataset.files))):
                sample_specs.append(("ood", fn))
            sources["ood"] = ood_dataset

        # Demo source: 3 committed test images in the repo root (no GT).
        from pathlib import Path as _Path
        repo_root = _Path(__file__).resolve().parent.parent
        demo_filenames = ["Test1.png", "Test2.jpg", "Test3.jpg"]
        demo_present = [f for f in demo_filenames if (repo_root / f).exists()]
        if demo_present:
            demo_dataset = OODImageOnlyDataset(
                img_dir=str(repo_root),
                num_axes=self.schema.num_axes,
                explicit_filenames=demo_present,
            )
            demo_dataset.set_schema(self.schema)
            for fn in demo_present:
                sample_specs.append(("demo", fn))
            sources["demo"] = demo_dataset
        else:
            print("QUALITATIVE_WARN no demo Test{1,2,3} images found at repo root; skipping")

        qualitative_export_epochs = compute_export_epochs(
            start_epoch=start_epoch,
            effective_epochs=effective_epochs,
            qualitative_every=self.config.qualitative_every,
        )
        qualitative_export_epoch_set = set(qualitative_export_epochs)
        qualitative_writer = LLMRoutedQualitativeHistoryWriter(
            save_dir=self.config.save_dir,
            sample_specs=sample_specs,
            sources=sources,
            export_epochs=qualitative_export_epochs,
        )

        total_optimizer_steps = opt_steps_per_epoch * effective_epochs

        # LR scheduler: linear warmup, then either constant or cosine annealing.
        warmup_steps = max(1, int(total_optimizer_steps * self.config.warmup_fraction))
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=self.config.warmup_start_factor,
            total_iters=warmup_steps,
        )
        if self.config.lr_schedule == "constant":
            post_warmup_scheduler = LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        else:
            cosine_steps = max(1, total_optimizer_steps - warmup_steps)
            # Per-group cosine: each group anneals from its own base_lr to factor * base_lr,
            # so decoder's eta_min is decoder_lr * factor (not backbone_lr * factor).
            post_warmup_scheduler = LambdaLR(
                optimizer,
                lr_lambda=make_cosine_multiplier(self.config.lr_eta_min_factor, cosine_steps),
            )
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, post_warmup_scheduler], milestones=[warmup_steps])
        # Fast-forward the scheduler if resuming from a checkpoint.
        if global_step > 0:
            resumed_optimizer_steps = global_step
            for _ in range(min(resumed_optimizer_steps, total_optimizer_steps)):
                scheduler.step()

        effective_state = TrainingState(
            epoch=start_epoch,
            completed_epochs=start_epoch,
            global_step=global_step,
            best_val_miou=best_val_miou,
        )
        self._log_static_config(steps_per_epoch, total_steps, subset_filenames, effective_state)

        git_state = collect_git_state(auto_commit=self.config.wandb_auto_commit)
        write_git_state(self.config.save_dir, git_state)
        if git_state["available"]:
            print(
                f"GIT_STATE branch={git_state['branch']} commit={git_state['commit']} "
                f"dirty={git_state['is_dirty']} auto_commit_created={git_state['auto_commit_created']}"
            )
            if git_state["auto_commit_message"] is not None:
                print(f"GIT_AUTO_COMMIT message={git_state['auto_commit_message']}")
        if git_state["error"] is not None:
            print(f"Warning: {git_state['error']}")

        wandb_run = self._build_wandb_run(
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
            subset_filenames=subset_filenames,
            git_state=git_state,
            start_epoch=start_epoch,
            best_val_miou=best_val_miou,
        )

        # Hoist image-token-id / spatial-merge-size resolution out of the per-batch
        # loop; these depend only on the tokenizer and visual backbone config.
        spatial_merge_size = resolve_spatial_merge_size(model)
        image_token_id = int(
            getattr(tokenizer, "image_token_id", None)
            or tokenizer.convert_tokens_to_ids("<|image_pad|>")
        )

        ema: EMAState | None = None
        if self.config.ema_decay is not None:
            ema = EMAState(self.config.ema_decay, model, decoder)
            print(f"EMA enabled decay={self.config.ema_decay}")

        model.train()
        decoder.train()
        run_failed = False
        epoch = start_epoch
        try:
            for epoch in range(start_epoch + 1, start_epoch + effective_epochs + 1):
                epoch_loss_sum = 0.0
                epoch_micro_steps = 0
                epoch_optimizer_steps = 0

                micro_idx = -1
                for window in windowed(dataloader, self.config.grad_accum):
                    if self.config.coarse_pixel_weighted_accum:
                        prepared_window = [
                            prepare_model_inputs(tokenizer, b["messages"], model_device)
                            for b in window
                        ]
                        Dc_window = coarse_window_denominators(
                            [b["mask"].to(model_device) for b in window],
                            [pw["image_grid_thw"] for pw in prepared_window],
                            schema=self.schema,
                            spatial_merge_size=spatial_merge_size,
                            decoder_upsample=decoder.decoder_upsample,
                            class_weights_per_axis=class_weights_per_axis,
                            # Must equal compute_llm_as_repr_losses' mask_conditional
                            # so the pre-scan denominator matches the forward's:
                            # corn conditions on rank>=k, coral does not.
                            mask_conditional=(self.config.head_type == "corn"),
                        )
                    for j, batch in enumerate(window):
                        micro_idx += 1
                        epoch_micro_steps += 1
                        is_optimizer_step = (j == len(window) - 1)
                        if self.config.coarse_pixel_weighted_accum:
                            inputs = prepared_window[j]
                        else:
                            inputs = prepare_model_inputs(tokenizer, batch["messages"], model_device)
                        target_mask = batch["mask"].to(model_device)

                        _, last_hidden, _ = forward_vlm_with_features_and_logits(
                            model, inputs, no_grad=False,
                        )

                        image_token_positions = identify_image_token_positions(
                            input_ids=inputs["input_ids"].detach().cpu(),
                            image_grid_thw=inputs["image_grid_thw"].detach().cpu(),
                            image_token_id=image_token_id,
                            spatial_merge_size=spatial_merge_size,
                        )
                        target_rank_per_axis = target_mask.permute(0, 2, 3, 1).contiguous()  # (B, H, W, N)
                        valid = (target_rank_per_axis >= 0).all(dim=-1)

                        decoder_out = decoder(
                            last_hidden=last_hidden,
                            image_grid_thw=inputs["image_grid_thw"],
                            image_token_positions=image_token_positions,
                            image=batch["image"].to(model_device, dtype=torch.float32),
                            spatial_merge_size=spatial_merge_size,
                            target_rank_per_axis=target_rank_per_axis,
                            valid_mask=valid,
                        )
                        loss_terms = compute_llm_as_repr_losses(
                            axis_logits=decoder_out["axis_logits"],
                            coarse_axis_logits=decoder_out["coarse_axis_logits"],
                            sample_records=decoder_out["sample_records"],
                            target_rank_per_axis=target_rank_per_axis,
                            valid=valid,
                            schema=self.schema,
                            class_weights_per_axis=class_weights_per_axis,
                            variant=self.config.corn_loss_variant,
                            focal_gamma=self.config.focal_gamma,
                            focal_alpha=self.config.focal_alpha,
                            margin=self.config.corn_margin,
                            head_type=self.config.head_type,
                            coral_mono_weight=self.config.coral_mono_weight,
                            return_coarse_parts=self.config.coarse_pixel_weighted_accum,
                        )
                        loss_dict = {
                            "rank_loss": loss_terms["total"],
                            "rank_loss_per_axis": [loss_terms[n] for n in self.schema.names],
                        }
                        probe_log: dict[str, float] = {}
                        prospective_step = global_step + 1

                        if self.config.coarse_pixel_weighted_accum:
                            mono_loss = None
                            mono_weight = 0.0
                            if self.config.head_type == "coral_relaxed":
                                mono_loss = {n: loss_terms[f"{n}_mono"] for n in self.schema.names}
                                mono_weight = self.config.coral_mono_weight
                            loss = coarse_pooled_micro_loss(
                                {n: loss_terms[f"{n}_coarse_num"] for n in self.schema.names},
                                {n: loss_terms[f"{n}_point"] for n in self.schema.names},
                                Dc_window,
                                self.config.grad_accum,
                                schema=self.schema,
                                mono_loss=mono_loss,
                                mono_weight=mono_weight,
                            )
                            loss_for_log = float(loss_terms["total"].detach().cpu().item())
                            loss.backward()
                        else:
                            loss = loss_terms["total"]
                            loss_for_log = float(loss.detach().cpu().item())
                            loss = loss / self.config.grad_accum
                            loss.backward()

                        if is_optimizer_step:
                            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.config.grad_clip_norm)
                            # grad_norm here is the PRE-CLIP total norm. Post-clip norm
                            # = min(grad_norm, max_norm).
                            grad_norm_postclip = min(float(grad_norm), float(self.config.grad_clip_norm))
                            optimizer.step()
                            scheduler.step()
                            # Grad-norm collection must run BEFORE optimizer.zero_grad().
                            # Gate it on the same log cadence as the wandb block — these
                            # values are only consumed there, and each .item() forces a
                            # CUDA->CPU sync. ``prospective_step`` mirrors the
                            # post-increment ``global_step`` used by the wandb gate.
                            _llm_routed_log_step = (
                                prospective_step % self.config.log_every == 0
                                or prospective_step == 1
                            )
                            if _llm_routed_log_step:
                                named = [(n, p) for n, p in decoder.named_parameters() if p.requires_grad]
                                prefix_groups = {
                                    "input_mlp": ["input_mlp"],
                                    "res_block_pre": ["res_block_pre"],
                                    "upsample": ["up_stages"],
                                    "rgb_skip": ["rgb_skip_proj"],
                                    "axis_heads": ["axis_heads"],
                                    "refiner": ["refiner.encoder", "refiner.point_heads"],
                                    # mobilevit fine_encoder: trainable 1x1 adapters
                                    # (mvit_encoder.stage_adapters.*, .pointrend_adapter.*);
                                    # frozen backbone params are excluded by the
                                    # requires_grad filter above.
                                    "mvit": ["mvit_encoder"],
                                }
                                grad_groups = gradient_norms_per_group(
                                    named_params=named,
                                    prefix_groups=prefix_groups,
                                )
                                for group_name, norm in grad_groups.items():
                                    probe_log[f"grad_norm/{group_name}"] = float(norm)
                            optimizer.zero_grad(set_to_none=True)
                            if ema is not None:
                                ema.update()

                            global_step += 1
                            epoch_optimizer_steps += 1
                        loss_value = loss_for_log
                        rank_loss_value = float(loss_dict["rank_loss"].detach().cpu().item())
                        current_lr = optimizer.param_groups[0]["lr"]
                        epoch_loss_sum += loss_value

                        if is_optimizer_step and ((global_step % self.config.log_every == 0) or (global_step == 1)):
                            msg = (
                                f"ITER {global_step}/{total_steps} epoch={epoch} loss={loss_value:.6f} "
                                f"rank={rank_loss_value:.6f} "
                                f"lr={current_lr:.2e} grad_norm={float(grad_norm):.4f}"
                            )
                            print(msg)

                        if is_optimizer_step and wandb_run is not None:
                            # Training always uses CORN-style losses, so log keys
                            # use the "corn_*" prefix. Internal dict keys (e.g.
                            # loss_dict["rank_loss"]) are unchanged.
                            log_payload = {
                                "loss/total": loss_value,
                                "loss/corn": rank_loss_value,
                                "optim/lr": current_lr,
                                "optim/grad_norm": float(grad_norm),
                                "epoch": epoch,
                            }
                            for axis_idx, axis_name in enumerate(self.schema.names):
                                log_payload[f"loss/corn_{axis_name}"] = loss_dict["rank_loss_per_axis"][axis_idx]
                            log_payload["optim/grad_norm_postclip"] = float(grad_norm_postclip)
                            log_payload.update(probe_log)
                            wandb.log(log_payload, step=global_step)

                if epoch_micro_steps == 0:
                    break

                epoch_avg_loss = epoch_loss_sum / max(1, epoch_micro_steps)
                print(
                    f"EPOCH_SUMMARY epoch={epoch} avg_loss={epoch_avg_loss:.6f} "
                    f"steps={epoch_micro_steps} optimizer_steps={epoch_optimizer_steps}"
                )
                if wandb_run is not None:
                    wandb.log({"epoch/avg_scaled_loss": epoch_avg_loss, "epoch": epoch}, step=global_step)

                # Shared evaluator for the val pass below and the per-epoch
                # TEST/OOD pass further down.
                def _run_eval(eval_dataloader):
                    from roadseg.training import evaluate_llm_as_repr
                    return evaluate_llm_as_repr(
                        model=model,
                        tokenizer=tokenizer,
                        decoder=decoder,
                        dataloader=eval_dataloader,
                        config=self.config,
                        class_weights_per_axis=class_weights_per_axis,
                        epoch_idx=epoch,
                    )

                if ema is not None:
                    ema.apply_shadow()
                try:
                    val_metrics, val_probe_log = _run_eval(val_dataloader)
                finally:
                    if ema is not None:
                        ema.restore()
                val_per_axis_str = " ".join(
                    f"corn_loss_{n}={val_metrics.rank_loss_by_axis.get(n, float('nan')):.6f} "
                    f"corn_acc_{n}={val_metrics.rank_acc_by_axis.get(n, float('nan')):.6f}"
                    for n in self.schema.names
                )
                print(
                    f"VAL_SUMMARY epoch={epoch} "
                    f"corn_loss={val_metrics.rank_loss_total:.6f} "
                    + val_per_axis_str
                )
                # Probe A: did the PointRend refiner help vs bilinear-upsampled coarse?
                miou_coarse = val_probe_log.get("val/miou_coarse", float("nan"))
                gain = val_probe_log.get("val/refinement_miou_gain", float("nan"))
                print(
                    f"REFINEMENT_GAIN epoch={epoch} "
                    f"miou_coarse={miou_coarse:.6f} "
                    f"miou_refined={val_metrics.mean_miou:.6f} "
                    f"gain={gain:+.6f}"
                )
                if wandb_run is not None:
                    payload = val_metrics.to_log_dict()
                    payload["epoch"] = epoch
                    payload.update(val_probe_log)
                    wandb.log(payload, step=global_step)

                # Per-epoch OOD/test tracking (log-only — selection stays on
                # val mean_miou so the benchmark never becomes training signal).
                if (test_dataloader is not None or self.config.anomaly_root) and (
                    epoch % self.config.ood_eval_every == 0
                ):
                    if ema is not None:
                        ema.apply_shadow()
                    try:
                        if test_dataloader is not None:
                            test_metrics, _ = _run_eval(test_dataloader)
                            test_miou_str = " ".join(
                                f"miou_{n}={test_metrics.miou_by_axis.get(n, float('nan')):.6f}"
                                for n in self.schema.names
                            )
                            print(
                                f"TEST_SUMMARY epoch={epoch} "
                                f"mean_miou={test_metrics.mean_miou:.6f} "
                                + test_miou_str + " "
                                + f"corn_loss={test_metrics.rank_loss_total:.6f}"
                            )
                            if wandb_run is not None:
                                tpayload = {
                                    k.replace("val/", "test/", 1): v
                                    for k, v in test_metrics.to_log_dict().items()
                                }
                                tpayload["epoch"] = epoch
                                wandb.log(tpayload, step=global_step)
                        if self.config.anomaly_root and "vul" in self.schema.names:
                            from roadseg.anomaly_eval import evaluate_anomaly_per_rank

                            anom = evaluate_anomaly_per_rank(
                                model, tokenizer, decoder, self.config.anomaly_root,
                                self.schema,
                                limit=self.config.anomaly_limit,
                            )
                            print(
                                f"ANOMALY_SUMMARY epoch={epoch} "
                                + " ".join(
                                    f"{k.split('/', 1)[1]}={v:.4f}"
                                    for k, v in sorted(anom.items())
                                )
                            )
                            if wandb_run is not None:
                                anom_payload = dict(anom)
                                anom_payload["epoch"] = epoch
                                wandb.log(anom_payload, step=global_step)
                    finally:
                        if ema is not None:
                            ema.restore()

                if epoch in qualitative_export_epoch_set:
                    rendered_panels = qualitative_writer.export_epoch_samples(
                        model=model,
                        tokenizer=tokenizer,
                        decoder=decoder,
                        dataset=val_dataset,
                        epoch=epoch,
                    )
                    # The writer returns ``[(stem, PIL.Image), ...]`` so we can
                    # log the in-memory panels to W&B without re-reading the
                    # just-saved PNGs.
                    if (
                        wandb_run is not None
                        and isinstance(rendered_panels, list)
                        and rendered_panels
                    ):
                        log_dict = {}
                        for stem, panel in rendered_panels:
                            # stem is "<source>__<original_stem>"
                            if "__" in stem:
                                src, orig = stem.split("__", 1)
                                key = f"qualitative/{src}/{orig}"
                            else:
                                key = f"qualitative/{stem}"
                            log_dict[key] = wandb.Image(panel)
                        wandb.log(log_dict, step=global_step)

                # Best checkpoint = highest mean_miou (with absent-class skip).
                # Replaces the corn_loss_total criterion that selected the
                # most-calibrated checkpoint. Spec § Best-checkpoint criterion.
                current_score = float(val_metrics.mean_miou)
                score_label = "val_mean_miou"
                # Higher is better for mean_miou. Compare with NaN-safety: a
                # NaN current score is never an improvement.
                is_improvement = (
                    not math.isnan(current_score)
                    and (best_val_miou is None or current_score > best_val_miou)
                )
                if is_improvement:
                    best_val_miou = current_score
                    best_state = TrainingState(
                        epoch=epoch,
                        completed_epochs=epoch,
                        global_step=global_step,
                        best_val_miou=best_val_miou,
                    )
                    if ema is not None:
                        ema.apply_shadow()
                    try:
                        save_best_checkpoint(
                            model=model,
                            tokenizer=tokenizer,
                            decoder=decoder,
                            save_dir=self.config.save_dir,
                            metric_name=score_label,
                            metric_value=best_val_miou,
                            epoch=epoch,
                            model_name=self.config.model_name,
                            optimizer=optimizer,
                            training_state=best_state,
                        )
                    finally:
                        if ema is not None:
                            ema.restore()
                    print(f"BEST_CHECKPOINT epoch={epoch} {score_label}={best_val_miou:.6f}")

                # Per-epoch resumable last checkpoint (spec § Change 3).
                # Uses raw training weights (NOT EMA shadow): optimizer momenta must align.
                per_epoch_state = TrainingState(
                    epoch=epoch,
                    completed_epochs=epoch,
                    global_step=global_step,
                    best_val_miou=best_val_miou,
                )
                save_last_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    decoder=decoder,
                    save_dir=self.config.save_dir,
                    model_name=self.config.model_name,
                    optimizer=optimizer,
                    training_state=per_epoch_state,
                )

        except Exception:
            run_failed = True
            raise
        finally:
            if run_failed:
                print("Skipping last checkpoint save because training exited with an exception.")
            else:
                # Always keep a resumable last checkpoint, even if it is not the best one.
                final_state = TrainingState(
                    epoch=epoch,
                    completed_epochs=epoch,
                    global_step=global_step,
                    best_val_miou=best_val_miou,
                )
                save_last_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    decoder=decoder,
                    save_dir=self.config.save_dir,
                    model_name=self.config.model_name,
                    optimizer=optimizer,
                    training_state=final_state,
                )
                try:
                    qualitative_writer.finalize()
                except Exception as exc:
                    print(f"Warning: qualitative finalize failed: {exc}")
            if wandb_run is not None:
                wandb.finish()
