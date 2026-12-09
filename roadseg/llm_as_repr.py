"""Direction B (2026-05-21): LLM hiddens as the primary representation.

This module hosts the spatial decoder (with PointRend-style refinement -
spec 2026-05-22-pointrend-refinement) and the per-axis CORN losses
(L_coarse + L_point).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from roadseg.decoder_utils import PixelShuffleUp, identify_image_token_positions


def _derive_subdivision_steps(
    patch_size: int,
    spatial_merge_size: int,
    decoder_upsample: int = 8,
) -> int:
    """Auto-derive PointRend subdivision steps to match image resolution.

    For a vision backbone with patch_size p and spatial_merge_size m, the
    LLM grid is `image_size / (p * m)` per spatial axis. The decoder
    already does `decoder_upsample` × upsample via PixelShuffleUp blocks,
    so the refiner must contribute the remaining `(p * m) / decoder_upsample`
    factor. Each PointRend subdivision step doubles the grid, hence
    `steps = round(log2(remaining))`, clamped to >= 1.

    Qwen3.5-VL (p=16, m=2 -> need=32): u=4 -> steps=3; u=8 -> steps=2 (exact).
    Qwen2-VL   (p=14, m=2 -> need=28): u=4 -> steps=3 (14% overshoot).
    """
    need_upsample = int(patch_size) * int(spatial_merge_size)
    refiner_upsample = max(1.0, need_upsample / float(decoder_upsample))
    return max(1, round(math.log2(refiner_upsample)))


class _ResBlock(nn.Module):
    """Compact residual conv block used inside the spatial decoder."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(max(1, channels // 32), channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(max(1, channels // 32), channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.dropout(self.norm2(self.conv2(h)))
        return F.gelu(h + residual)


class _InputProjMLP(nn.Module):
    """2-layer pointwise projection text_dim -> mid -> C, GroupNorm + GELU between and after."""

    def __init__(self, text_dim: int, mid_dim: int, out_channels: int):
        super().__init__()
        self.fc1 = nn.Conv2d(text_dim, mid_dim, kernel_size=1)
        self.norm1 = nn.GroupNorm(max(1, mid_dim // 32), mid_dim)
        self.fc2 = nn.Conv2d(mid_dim, out_channels, kernel_size=1)
        self.norm2 = nn.GroupNorm(max(1, out_channels // 32), out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.norm1(self.fc1(x)))
        x = F.gelu(self.norm2(self.fc2(x)))
        return x


class _UpsampleFuseRGB(nn.Module):
    """One late-fusion upsample stage.

    PixelShuffleUp on LLM features (LLM-only) -> GroupNorm; interpolate the RGB
    skip to the upsampled resolution -> GroupNorm; concat; 3x3 mix conv whose
    RGB-input columns are zero-initialised (so RGB contributes nothing at step
    0); GroupNorm + GELU; then the kept ResBlock on the fused features.
    """

    def __init__(self, channels: int, rgb_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = PixelShuffleUp(channels, channels)
        self.llm_norm = nn.GroupNorm(max(1, channels // 32), channels)
        self.rgb_norm = nn.GroupNorm(max(1, rgb_channels // 32), rgb_channels)
        self.mix = nn.Conv2d(channels + rgb_channels, channels, kernel_size=3, padding=1)
        with torch.no_grad():
            self.mix.weight[:, channels:, :, :].zero_()   # zero the RGB-input columns
        self.mix_norm = nn.GroupNorm(max(1, channels // 32), channels)
        self.res_block = _ResBlock(channels, dropout=dropout)

    def forward(self, x: torch.Tensor, rgb_skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        rgb = F.interpolate(rgb_skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([self.llm_norm(x), self.rgb_norm(rgb)], dim=1)
        x = F.gelu(self.mix_norm(self.mix(fused)))
        x = self.res_block(x)
        return x


class LLMAsReprDecoder(nn.Module):
    """Spec § 3 spatial decoder. Consumes only ``last_hidden`` + the RGB image."""

    arch_version = "llm_as_repr_v2"

    def __init__(
        self,
        *,
        text_dim: int,
        decoder_channels: int,
        k_per_axis: tuple[int, ...],
        # Self-describing schema carried on the decoder (and into checkpoints):
        # which attributes, their question text, and colormap direction.
        axis_names: tuple[str, ...],
        questions: tuple[str, ...],
        high_is_good: tuple[bool, ...],
        head_type: str = "corn",
        # Per-axis logit-bias init for the nominal head, one (K_a,) tensor per
        # axis in schema order. Supplied by ``build_llm_as_repr_decoder``; the
        # decoder itself does not see the schema, so it cannot build the prior.
        nominal_bias_per_axis: list[torch.Tensor] | None = None,
        dropout: float = 0.0,
        # v2 input block + late-fusion upsample config (spec 2026-05-28):
        input_mlp_mid_dim: int = 256,
        rgb_skip_channels: int = 64,
        decoder_upsample: int = 8,
        # PointRend refiner config (defaults match spec §3.5):
        fine_encoder_channels: int = 128,
        point_head_fc_dim: int = 256,
        point_head_num_fc: int = 3,
        coarse_pred_each_layer: bool = True,
        subdivision_steps: int | None = None,
        points_per_step: int = 2048,
        oversample_k: int = 3,
        importance_beta: float = 0.75,
        # Auto-derive subdivision_steps from model geometry when caller passes None.
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        # Fine-feature/skip encoder backbone (spec u8 C3): "cnn" keeps the
        # shared RGBFineEncoder (default, byte-identical); "mobilevit" swaps in
        # the frozen MobileViT-XXS pyramid + adapters. ``pretrained_guidance``
        # lets tests skip the timm weight download.
        fine_encoder: str = "cnn",
        pretrained_guidance: bool = True,
        # Ablation: drop the point loss + bilinear-upsample coarse instead of
        # running PointRend subdivision. The refiner is still built (so weight
        # shapes / checkpoints are unchanged) but never called.
        ablate_pointrend: bool = False,
    ):
        super().__init__()
        if text_dim <= 0:
            raise ValueError(f"text_dim must be > 0, got {text_dim}")
        if decoder_channels <= 0:
            raise ValueError(f"decoder_channels must be > 0, got {decoder_channels}")
        if subdivision_steps is None:
            subdivision_steps = _derive_subdivision_steps(
                patch_size, spatial_merge_size, int(decoder_upsample)
            )
        self.text_dim = int(text_dim)
        self.decoder_channels = int(decoder_channels)
        self.k_per_axis = tuple(int(k) for k in k_per_axis)
        self.axis_names = tuple(axis_names)
        self.questions = tuple(questions)
        self.high_is_good = tuple(high_is_good)
        self.input_mlp_mid_dim = int(input_mlp_mid_dim)
        self.rgb_skip_channels = int(rgb_skip_channels)
        self.decoder_upsample = int(decoder_upsample)
        self.fine_encoder = str(fine_encoder)
        self.ablate_pointrend = bool(ablate_pointrend)

        # Input block: MLP (ResBlock kept).
        self.input_mlp = _InputProjMLP(self.text_dim, self.input_mlp_mid_dim, self.decoder_channels)
        self.res_block_pre = _ResBlock(self.decoder_channels, dropout=dropout)
        # Late-fusion upsample: log2(decoder_upsample) stages.
        num_stages = int(round(math.log2(self.decoder_upsample)))
        self.up_stages = nn.ModuleList([
            _UpsampleFuseRGB(self.decoder_channels, self.rgb_skip_channels, dropout=dropout)
            for _ in range(num_stages)
        ])
        if self.decoder_upsample != 2 ** len(self.up_stages):
            raise ValueError(
                f"decoder_upsample must be a power of 2; got {self.decoder_upsample} "
                f"which does not equal 2 ** {len(self.up_stages)} stages."
            )
        # Project the shared RGB encoder's features down to the skip width.
        # Used only by the cnn fine_encoder path; the mobilevit path's per-level
        # adapters do their own projection, so this conv is unused there.
        self.rgb_skip_proj = nn.Conv2d(fine_encoder_channels, int(rgb_skip_channels), kernel_size=1)

        # Per-axis ordinal heads (head_type-routed, CORAL spec §4.1).
        from roadseg.rank_heads import make_axis_head
        self.head_type = str(head_type)
        # Nominal head: per-channel logit(freq) bias init aligned to k_per_axis.
        # The caller (build_llm_as_repr_decoder) builds the prior from the schema
        # and passes it in via nominal_bias_per_axis; None falls back to the flat
        # focal_prior_bias() inside the head.
        self.axis_heads = nn.ModuleList([
            make_axis_head(
                self.head_type,
                self.decoder_channels,
                k,
                nominal_bias_init=(
                    nominal_bias_per_axis[i] if nominal_bias_per_axis is not None else None
                ),
            )
            for i, k in enumerate(self.k_per_axis)
        ])

        # PointRend refinement: shared RGB encoder + per-axis point heads.
        strict_ladders = None
        if self.head_type == "coral_strict":
            strict_ladders = [h.bias_ladder for h in self.axis_heads]
        from roadseg.pointrend_refiner import PointRendRefiner
        self.refiner = PointRendRefiner(
            fine_channels=fine_encoder_channels,
            k_per_axis=self.k_per_axis,
            point_head_fc_dim=point_head_fc_dim,
            point_head_num_fc=point_head_num_fc,
            coarse_pred_each_layer=coarse_pred_each_layer,
            subdivision_steps=subdivision_steps,
            points_per_step=points_per_step,
            oversample_k=oversample_k,
            importance_beta=importance_beta,
            head_type=self.head_type,
            strict_bias_ladders=strict_ladders,
            nominal_bias_per_axis=nominal_bias_per_axis,
            build_encoder=(self.fine_encoder == "cnn"),
        )

        # Optional MobileViT pyramid encoder (spec u8 C3). Constructed ONLY in
        # the mobilevit path; the cnn path keeps the shared RGBFineEncoder above.
        if self.fine_encoder == "mobilevit":
            from roadseg.mobilevit_encoder import MobileViTFineEncoder
            self.mvit_encoder = MobileViTFineEncoder(
                num_stages=len(self.up_stages),
                rgb_skip_channels=int(rgb_skip_channels),
                fine_encoder_channels=fine_encoder_channels,
                pretrained=pretrained_guidance,
            )
        else:
            self.mvit_encoder = None

    def shape_report(self) -> dict:
        return {
            "arch_version": self.arch_version,
            "text_dim": self.text_dim,
            "decoder_channels": self.decoder_channels,
            "k_per_axis": list(self.k_per_axis),
            "head_type": self.head_type,
            "input_mlp_mid_dim": self.input_mlp_mid_dim,
            "rgb_skip_channels": self.rgb_skip_channels,
            "decoder_upsample": self.decoder_upsample,
            "points_per_step": int(self.refiner.points_per_step),
            "subdivision_steps": int(self.refiner.subdivision_steps),
            "fine_encoder": self.fine_encoder,
            "ablate_pointrend": bool(self.ablate_pointrend),
        }

    @staticmethod
    def _resolve_grid(image_grid_thw: torch.Tensor, spatial_merge_size: int) -> tuple[int, int]:
        """Pull the merged-grid (gh, gw) from image_grid_thw; reject batch with mismatched grids."""
        if image_grid_thw.dim() == 1:
            image_grid_thw = image_grid_thw.unsqueeze(0)
        if image_grid_thw.dim() != 2 or image_grid_thw.shape[1] != 3:
            raise ValueError(
                f"image_grid_thw must be (B, 3); got {tuple(image_grid_thw.shape)}"
            )
        merge = max(1, int(spatial_merge_size))
        gh_set = set()
        gw_set = set()
        for row in image_grid_thw.tolist():
            t, gh, gw = (int(x) for x in row)
            gh_set.add(gh // merge)
            gw_set.add(gw // merge)
        if len(gh_set) != 1 or len(gw_set) != 1:
            raise ValueError(
                "image_grid_thw rows produce mismatched merged grids; "
                f"got gh={gh_set}, gw={gw_set}"
            )
        return next(iter(gh_set)), next(iter(gw_set))

    def forward(
        self,
        *,
        last_hidden: torch.Tensor,
        image_grid_thw: torch.Tensor,
        image_token_positions: list[tuple[int, int]],
        image: torch.Tensor,
        spatial_merge_size: int = 2,
        target_rank_per_axis: torch.Tensor | None = None,  # (B, H, W, num_axes)
        valid_mask: torch.Tensor | None = None,             # (B, H, W) bool
        zero_modality: str | None = None,                   # spec § 5.3 probe; forwarded to refiner
    ) -> dict:
        """Decoder forward.

        Args:
            last_hidden: ``(B, S, text_dim)`` LLM mid-layer hidden state.
            image_grid_thw: ``(B, 3)`` long; raw vision-encoder grid (t, gh, gw).
            image_token_positions: ``[(start, end)]`` per sample (exclusive).
            image: ``(B, 3, H, W)`` full-resolution RGB tensor (post-augmentation).
            spatial_merge_size: visual backbone's spatial merge factor (default 2).
            target_rank_per_axis: ``(B, H, W, num_axes)`` long; training-only
                per-pixel rank targets used to seed PointRend's importance
                sampling. Required when ``self.training`` is True.
            valid_mask: ``(B, H, W)`` bool; training-only validity mask paired
                with ``target_rank_per_axis``. Required when ``self.training``
                is True.

        Returns:
            Dict with three keys:
              * ``axis_logits``: list of ``(B, K_a - 1, H, W)`` refined logits
                upsampled to ``image`` resolution.
              * ``coarse_axis_logits``: list of ``(B, K_a - 1, u*gh, u*gw)``
                (u = ``decoder_upsample``) dense head outputs before PointRend
                refinement (used by ``L_coarse``).
              * ``sample_records``: list of dicts, one per axis. At training,
                each dict carries the sparse point logits + targets +
                validity sampled by PointRend; at inference it is ``{}``.
        """
        if last_hidden.dim() != 3:
            raise ValueError(
                f"last_hidden must be (B, S, text_dim); got {tuple(last_hidden.shape)}"
            )
        B, _, D = last_hidden.shape
        if D != self.text_dim:
            raise ValueError(
                f"last_hidden text_dim mismatch: expected {self.text_dim}, got {D}"
            )
        if image.dim() != 4 or image.shape[0] != B or image.shape[1] != 3:
            raise ValueError(
                f"image must be (B, 3, H, W) with B={B}; got {tuple(image.shape)}"
            )
        if len(image_token_positions) != B:
            raise ValueError(
                f"image_token_positions length {len(image_token_positions)} != B={B}"
            )
        gh, gw = self._resolve_grid(image_grid_thw, spatial_merge_size)

        # Slice + reshape the image-token region into (B, gh, gw, D).
        grid_feats = last_hidden.new_zeros((B, gh * gw, self.text_dim))
        for b, (start, end) in enumerate(image_token_positions):
            n = end - start
            if n != gh * gw:
                raise ValueError(
                    f"sample {b}: image-token run length {n} != gh*gw {gh * gw}"
                )
            grid_feats[b] = last_hidden[b, start:end].to(grid_feats.dtype)
        grid_map = grid_feats.transpose(1, 2).reshape(B, self.text_dim, gh, gw)

        x = self.res_block_pre(self.input_mlp(grid_map.float()))

        # Fine-feature/skip encoder. The mobilevit path produces per-stage
        # skips at the matching up-stage resolutions plus a reduction-2 fine
        # map; the cnn path keeps the shared RGBFineEncoder owned by the
        # refiner. In both modes ``fine_feats`` (128-ch) is handed back to the
        # refiner via ``fine_features_override`` so it is computed once.
        if self.fine_encoder == "mobilevit":
            stage_skips, fine_feats = self.mvit_encoder(image.float(), gh, gw)
            if zero_modality == "rgb":
                stage_skips = [torch.zeros_like(s) for s in stage_skips]
                fine_feats = torch.zeros_like(fine_feats)
            for stage, skip in zip(self.up_stages, stage_skips):
                x = stage(x, skip)
        else:
            fine_feats = self.refiner.encoder(image.float())
            # Modality probe (spec § 5.3): ablate the dense RGB skip together
            # with the refiner's copy (the refiner zeroes its own fine_features
            # after the override), otherwise zero_rgb_miou under-measures RGB
            # reliance — the skip would still inject full RGB into the coarse
            # logits that seed the subdivision. Mirror the refiner: zero output.
            skip_src = torch.zeros_like(fine_feats) if zero_modality == "rgb" else fine_feats
            rgb_skip = self.rgb_skip_proj(skip_src)
            for stage in self.up_stages:
                x = stage(x, rgb_skip)

        coarse_axis_logits = [head(x) for head in self.axis_heads]
        if self.ablate_pointrend:
            # Ablation: no PointRend. Output is the coarse logits bilinearly
            # upsampled to image resolution, and the empty sample_records make
            # the per-axis point loss exactly zero (see compute_llm_as_repr_losses).
            target_size = image.shape[-2:]
            axis_logits = [
                F.interpolate(c, size=target_size, mode="bilinear", align_corners=False)
                for c in coarse_axis_logits
            ]
            sample_records = [{} for _ in coarse_axis_logits]
            # The eval loop reads these per-axis capture lists; reset them so its
            # `if not per_step or plogits is None: continue` guards skip cleanly
            # (the refiner never ran to populate them this forward).
            n_axes = len(coarse_axis_logits)
            self.refiner._last_eval_coords_per_step_per_axis = [[] for _ in range(n_axes)]
            self.refiner._last_eval_logits_per_axis = [None for _ in range(n_axes)]
        else:
            # Refiner runs inference subdivision always; at training, it also
            # produces sample_records used by the sparse point loss.
            axis_logits, sample_records = self.refiner(
                coarse_axis_logits=coarse_axis_logits,
                image=image,
                target_size=image.shape[-2:],
                target_rank_per_axis=target_rank_per_axis if self.training else None,
                valid_mask=valid_mask if self.training else None,
                fine_features_override=fine_feats,
                zero_modality=zero_modality,
            )
        return {
            "axis_logits": axis_logits,                # list of (B, K_a-1, H, W)
            "coarse_axis_logits": coarse_axis_logits,  # list of (B, K_a-1, u*gh, u*gw)
            "sample_records": sample_records,          # list of dicts (empty at inference)
        }


def compute_llm_as_repr_losses(
    *,
    axis_logits: list[torch.Tensor],
    coarse_axis_logits: list[torch.Tensor],
    sample_records: list[dict],
    target_rank_per_axis: torch.Tensor,
    valid: torch.Tensor,
    schema,
    class_weights_per_axis: dict[str, torch.Tensor] | None = None,
    variant: str = "focal",
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.5,
    margin: float = 3.0,
    head_type: str = "corn",
    coral_mono_weight: float = 0.1,
    return_coarse_parts: bool = False,
) -> dict[str, torch.Tensor]:
    """Per-axis L_coarse + L_point rank losses (CORN, CORAL, or nominal via head_type; spec § 4).

    Per axis::

        L_axis = L_coarse + L_point

    where L_coarse is dense ``corn_loss`` on ``coarse_axis_logits`` at its
    native 64x120 resolution, and L_point is ``corn_loss_sparse`` on the
    MLP-output logits at the training-time sampled points (from
    ``sample_records``). The same ``class_weights`` and variant kwargs
    propagate to both calls so the per-pixel reweighting policy is consistent.

    Total::

        L_total = sum_a L_a   (equal weight across all axes)

    ``head_type`` routes the loss: ``"corn"`` uses CORN chained
    conditional masking, while the CORAL heads (``"coral_strict"``,
    ``"coral_relaxed"``) train every gate on every valid pixel.
    ``"coral_relaxed"`` additionally adds the weighted monotonicity penalty
    per axis (weight ``coral_mono_weight``). ``"nominal"`` drops the ordinal
    structure entirely: ``nominal_focal_loss`` on K one-hot class channels
    (focal ``focal_alpha`` / ``focal_gamma``), no monotonicity term.

    Args:
        target_rank_per_axis: ``(B, H, W, N)`` long; per-pixel rank target for
            each of the N axes in ``schema`` order (no class->rank table).
        valid: ``(B, H, W)`` bool; per-pixel validity mask shared by all axes.
        schema: ``AttributeSchema`` providing ``names`` and ``k_per_axis``.

    Returns dict with keys, for each axis ``name`` in ``schema.names``::
        "<name>", "<name>_coarse", "<name>_point",
        "<name>_mono" (only when head_type == "coral_relaxed"),
        "<name>_coarse_num", "<name>_coarse_den" (only when
        return_coarse_parts=True; the raw coarse corn_loss numerator
        (graph-connected) and denominator (detached)),
        "total" (= sum over names, equal weight).
    """
    from roadseg.rank_heads import (
        corn_loss, corn_loss_sparse, coral_monotonicity_penalty,
        nominal_focal_loss, nominal_focal_loss_sparse,
    )

    names = schema.names
    k_per_axis = schema.k_per_axis
    mask_conditional = head_type == "corn"

    if not (len(axis_logits) == len(coarse_axis_logits) == len(sample_records) == len(names)):
        raise ValueError(
            f"expected {len(names)} per-axis entries; got "
            f"{len(axis_logits)}/{len(coarse_axis_logits)}/{len(sample_records)}"
        )

    losses: dict[str, torch.Tensor] = {}
    for axis_idx, name in enumerate(names):
        coarse = coarse_axis_logits[axis_idx]
        H_coarse, W_coarse = coarse.shape[-2:]
        tgt_axis = target_rank_per_axis[..., axis_idx]
        valid_axis = valid
        if tgt_axis.shape[-2:] != (H_coarse, W_coarse):
            tgt_axis = torch.nn.functional.interpolate(
                tgt_axis.unsqueeze(1).float(),
                size=(H_coarse, W_coarse), mode="nearest",
            ).squeeze(1).long()
            valid_axis = torch.nn.functional.interpolate(
                valid_axis.unsqueeze(1).float(),
                size=(H_coarse, W_coarse), mode="nearest",
            ).squeeze(1).bool()

        cw = None
        if class_weights_per_axis is not None:
            w = class_weights_per_axis.get(name)
            if w is not None:
                cw = w.to(device=coarse.device, dtype=coarse.dtype)

        # L_coarse - dense rank loss at 64x120.
        if head_type == "nominal":
            if return_coarse_parts:
                raise ValueError(
                    "return_coarse_parts is only supported for corn_loss-based heads"
                )
            l_coarse = nominal_focal_loss(
                logits=coarse, target_rank=tgt_axis, valid_mask=valid_axis,
                K=k_per_axis[axis_idx],
                alpha=focal_alpha, gamma=focal_gamma, class_weights=cw,
            )
        elif return_coarse_parts:
            coarse_num, coarse_den = corn_loss(
                logits=coarse, target_rank=tgt_axis, valid_mask=valid_axis,
                K=k_per_axis[axis_idx],
                class_weights=cw,
                variant=variant,
                focal_gamma=focal_gamma,
                margin=margin,
                mask_conditional=mask_conditional,
                return_parts=True,
            )
            l_coarse = coarse_num / coarse_den.clamp_min(1.0)
            losses[f"{name}_coarse_num"] = coarse_num
            losses[f"{name}_coarse_den"] = coarse_den.detach()
        else:
            l_coarse = corn_loss(
                logits=coarse, target_rank=tgt_axis, valid_mask=valid_axis,
                K=k_per_axis[axis_idx],
                class_weights=cw,
                variant=variant,
                focal_gamma=focal_gamma,
                margin=margin,
                mask_conditional=mask_conditional,
            )

        # L_point - sparse rank loss at sampled points.
        rec = sample_records[axis_idx]
        if not rec:
            l_point = coarse.new_zeros(())
        elif head_type == "nominal":
            l_point = nominal_focal_loss_sparse(
                point_logits=rec["point_logits"],
                point_target_rank=rec["point_target_rank"],
                point_valid=rec["point_valid"],
                K=k_per_axis[axis_idx],
                alpha=focal_alpha, gamma=focal_gamma, class_weights=cw,
            )
        else:
            l_point = corn_loss_sparse(
                point_logits=rec["point_logits"],
                point_target_rank=rec["point_target_rank"],
                point_valid=rec["point_valid"],
                K=k_per_axis[axis_idx],
                class_weights=cw,
                variant=variant,
                focal_gamma=focal_gamma,
                margin=margin,
                mask_conditional=mask_conditional,
            )

        losses[f"{name}_coarse"] = l_coarse
        losses[f"{name}_point"] = l_point
        losses[name] = l_coarse + l_point  # paper §4: sum with no re-weighting
        if head_type == "coral_relaxed":
            # Soft ordinality (CORAL spec §4.2): coarse + sparse point logits.
            pen = coral_monotonicity_penalty(coarse, valid_axis)
            if rec:
                pen = pen + coral_monotonicity_penalty(
                    rec["point_logits"].unsqueeze(-1),
                    rec["point_valid"].unsqueeze(-1),
                )
            losses[f"{name}_mono"] = pen
            losses[name] = losses[name] + float(coral_mono_weight) * pen

    total = None
    for name in names:
        total = losses[name] if total is None else total + losses[name]
    losses["total"] = total
    return losses
