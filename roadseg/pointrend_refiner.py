"""PointRend-style adaptive refinement for the llm_as_repr decoder.

Spec: docs/superpowers/specs/2026-05-22-pointrend-refinement-design.md
Replaces the Wu-2018 LearnedGuidedFilter in roadseg/llm_as_repr.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from roadseg.rank_heads import VALID_HEAD_TYPES
from roadseg.rank_heads import focal_prior_bias


def point_sample(
    features: torch.Tensor,
    point_coords: torch.Tensor,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Bilinear-sample ``features`` at ``point_coords``.

    Mirrors Detectron2's ``projects/PointRend/point_rend/point_features.py``
    ``point_sample`` semantics, adapted to a ``(y, x)`` coordinate convention.

    Args:
        features: ``(B, C, H, W)``.
        point_coords: ``(B, N, 2)`` in ``[0, 1]``, ``(y, x)`` order.
        mode: ``"bilinear"`` (default) or ``"nearest"``.

    Returns:
        ``(B, C, N)`` sampled feature vectors.
    """
    if features.dim() != 4:
        raise ValueError(f"features must be (B, C, H, W); got {tuple(features.shape)}")
    if point_coords.dim() != 3 or point_coords.shape[-1] != 2:
        raise ValueError(
            f"point_coords must be (B, N, 2); got {tuple(point_coords.shape)}"
        )
    if features.shape[0] != point_coords.shape[0]:
        raise ValueError(
            f"batch mismatch: features {features.shape[0]} vs coords {point_coords.shape[0]}"
        )
    # grid_sample expects (x, y) in [-1, 1].
    grid = torch.stack(
        [point_coords[..., 1], point_coords[..., 0]], dim=-1
    )  # (B, N, 2) in [0, 1], now (x, y)
    grid = grid * 2.0 - 1.0  # (B, N, 2) in [-1, 1]
    grid = grid.unsqueeze(2)  # (B, N, 1, 2) — grid_sample needs a 4D grid
    sampled = F.grid_sample(
        features, grid, mode=mode, align_corners=False, padding_mode="border",
    )
    return sampled.squeeze(3)  # (B, C, N)


@torch.no_grad()
def sample_biased_points(
    uncertainty: torch.Tensor,
    *,
    N: int,
    k: int = 3,
    beta: float = 0.75,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Paper §3.1 training-time point sampling on the coarse grid.

    Procedure:
      1. Over-generate ``k*N`` candidates uniformly random in [0,1]^2.
      2. Bilinear-sample uncertainty at those candidates.
      3. (NEW) If ``valid_mask`` is provided, nearest-sample validity at
         those candidates and set invalid candidates' uncertainty to -inf
         so they cannot enter the topk.
      4. Take the ``int(beta * N)`` MOST uncertain (largest values).
      5. Add ``N - int(beta * N)`` fresh uniform-random coverage points.
      6. Concatenate. Total = N.

    Note on ``valid_mask``: only the importance half (step 4) is gated.
    The coverage half (step 5) is uniform random over [0, 1] regardless,
    so callers wanting strict in-validity sampling should set beta=1.0.

    Args:
        uncertainty: ``(B, h, w)`` where larger = more uncertain.
        N: total points to return.
        k: over-generation factor (default 3).
        beta: importance fraction (default 0.75).
        valid_mask: optional ``(B, h, w)`` bool tensor. When provided,
            candidates landing in invalid positions are excluded from
            the importance topk.

    Returns:
        ``(B, N, 2)`` point coordinates in ``[0, 1]``, ``(y, x)`` order.
    """
    if uncertainty.dim() != 3:
        raise ValueError(
            f"uncertainty must be (B, h, w); got {tuple(uncertainty.shape)}"
        )
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0, 1]; got {beta}")
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")
    if valid_mask is not None:
        if valid_mask.shape != uncertainty.shape:
            raise ValueError(
                f"valid_mask shape {tuple(valid_mask.shape)} != "
                f"uncertainty shape {tuple(uncertainty.shape)}"
            )
    B = uncertainty.shape[0]
    device = uncertainty.device

    n_imp = int(beta * N)
    n_cov = N - n_imp

    # Step 1: kN uniform candidates.
    cand = torch.rand(B, k * N, 2, device=device)

    # Step 2: bilinear-sample uncertainty at candidates.
    cand_unc = point_sample(uncertainty.unsqueeze(1), cand).squeeze(1)  # (B, kN)

    # Step 3 (NEW): gate uncertainty by validity so invalid candidates
    # never enter the importance topk.
    if valid_mask is not None:
        cand_v = point_sample(
            valid_mask.float().unsqueeze(1), cand, mode="nearest",
        ).squeeze(1)
        cand_unc = cand_unc.masked_fill(cand_v < 0.5, float("-inf"))

    # Step 4: top-n_imp most uncertain candidates.
    if n_imp > 0:
        top_idx = cand_unc.topk(n_imp, dim=1).indices  # (B, n_imp)
        imp_pts = cand.gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 2))
    else:
        imp_pts = cand.new_zeros(B, 0, 2)

    # Step 5: fresh uniform coverage.
    if n_cov > 0:
        cov_pts = torch.rand(B, n_cov, 2, device=device)
    else:
        cov_pts = cand.new_zeros(B, 0, 2)

    return torch.cat([imp_pts, cov_pts], dim=1)  # (B, N, 2)


class RGBFineEncoder(nn.Module):
    """RGB → stride-4 fine feature map for PointRend-style sampling.

    Spec § 3.2: shared, axis-agnostic. Two stride-2 stem convs widen the
    representation while halving resolution twice; three dilated conv layers
    (d=1, 2, 4) extend the receptive field at stride 4 to ~60 input pixels;
    final 1×1 conv projects to ``out_channels``.

    Parameter count ≈ 250K with the defaults.
    """

    def __init__(self, out_channels: int = 128):
        super().__init__()
        if out_channels <= 0:
            raise ValueError(f"out_channels must be > 0, got {out_channels}")
        self.out_channels = int(out_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, 96, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.GroupNorm(8, 96), nn.GELU(),
        )
        self.proj = nn.Conv2d(96, self.out_channels, kernel_size=1)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.dim() != 4 or rgb.shape[1] != 3:
            raise ValueError(f"rgb must be (B, 3, H, W); got {tuple(rgb.shape)}")
        x = self.stem(rgb)
        x = self.context(x)
        return self.proj(x)


class PointHead(nn.Module):
    """Per-point MLP for PointRend refinement.

    Implemented as a stack of 1×1 ``Conv1d`` layers (PyTorch idiom for "MLP
    applied per point along the N axis"). Output dim is ``num_thresholds``
    (= K-1 in CORN). When ``coarse_pred_each_layer=True``, the K-1
    coarse-logit vector is concatenated to the hidden state at every layer
    (paper §3.2 default for instance segmentation, kept ON in this spec).
    """

    def __init__(
        self,
        *,
        fine_channels: int,
        num_thresholds: int,
        fc_dim: int = 256,
        num_fc: int = 3,
        coarse_pred_each_layer: bool = True,
        strict_bias_ladder: "torch.nn.Parameter | None" = None,
        nominal_prior_bias: float | None = None,
    ):
        super().__init__()
        if fine_channels <= 0:
            raise ValueError(f"fine_channels must be > 0, got {fine_channels}")
        if num_thresholds <= 0:
            raise ValueError(f"num_thresholds must be > 0, got {num_thresholds}")
        if num_fc < 1:
            raise ValueError(f"num_fc must be >= 1, got {num_fc}")

        self.fine_channels = int(fine_channels)
        self.num_thresholds = int(num_thresholds)
        self.fc_dim = int(fc_dim)
        self.num_fc = int(num_fc)
        self.coarse_pred_each_layer = bool(coarse_pred_each_layer)

        # Strict-CORAL mirror (CORAL spec §4.1): predictor emits ONE scalar and
        # the coarse head's bias ladder is added. Held in a plain list so the
        # shared Parameter is NOT re-registered here (it must appear exactly
        # once in the decoder state_dict, under the coarse head's key).
        self._strict_ladder_ref: list = [strict_bias_ladder]
        if (strict_bias_ladder is not None
                and strict_bias_ladder.numel() != self.num_thresholds):
            raise ValueError(
                f"strict_bias_ladder has {strict_bias_ladder.numel()} entries; "
                f"expected num_thresholds = {self.num_thresholds}"
            )

        in_dim = self.fine_channels + self.num_thresholds
        layers = []
        for k in range(self.num_fc):
            layers.append(nn.Conv1d(in_dim, self.fc_dim, kernel_size=1))
            in_dim = self.fc_dim
            if self.coarse_pred_each_layer:
                in_dim = in_dim + self.num_thresholds
        self.fc_layers = nn.ModuleList(layers)
        out_dim = 1 if strict_bias_ladder is not None else self.num_thresholds
        self.predictor = nn.Conv1d(in_dim, out_dim, kernel_size=1)
        if nominal_prior_bias is not None:
            with torch.no_grad():
                if torch.is_tensor(nominal_prior_bias):
                    if nominal_prior_bias.numel() != self.predictor.bias.numel():
                        raise ValueError(
                            "nominal_prior_bias length must match predictor out channels"
                        )
                    self.predictor.bias.copy_(
                        nominal_prior_bias.to(self.predictor.bias.dtype)
                    )
                else:
                    nn.init.constant_(self.predictor.bias, float(nominal_prior_bias))

    def forward(
        self,
        fine_at_pts: torch.Tensor,    # (B, fine_channels, N)
        coarse_at_pts: torch.Tensor,  # (B, num_thresholds, N)
    ) -> torch.Tensor:
        if fine_at_pts.shape[1] != self.fine_channels:
            raise ValueError(
                f"fine_at_pts has {fine_at_pts.shape[1]} channels; "
                f"expected {self.fine_channels}"
            )
        if coarse_at_pts.shape[1] != self.num_thresholds:
            raise ValueError(
                f"coarse_at_pts has {coarse_at_pts.shape[1]} channels; "
                f"expected {self.num_thresholds}"
            )
        x = torch.cat([fine_at_pts, coarse_at_pts], dim=1)
        for layer in self.fc_layers:
            x = F.relu(layer(x))
            if self.coarse_pred_each_layer:
                x = torch.cat([x, coarse_at_pts], dim=1)
        out = self.predictor(x)                       # (B, out_dim, N)
        ladder = self._strict_ladder_ref[0]
        if ladder is not None:
            out = out + ladder.view(1, -1, 1)         # (B, K-1, N)
        return out


@torch.no_grad()
def corn_uncertainty(corn_logits: torch.Tensor) -> torch.Tensor:
    """CORN per-pixel uncertainty: ``-min over k of |chained_prob_k - 0.5|``.

    The chained probability ``P(rank >= k+1)`` is the cumulative product of
    sigmoid thresholds. Larger uncertainty (closer to 0) → the predicted
    rank is one threshold-flip away from changing → refine here.

    Args:
        corn_logits: ``(B, K-1, h, w)``.

    Returns:
        ``(B, h, w)`` uncertainty map; larger = more uncertain (in [-0.5, 0]).
    """
    if corn_logits.dim() != 4:
        raise ValueError(
            f"corn_logits must be (B, K-1, h, w); got {tuple(corn_logits.shape)}"
        )
    probs = corn_logits.sigmoid()
    chained = probs.cumprod(dim=1)
    distance = (chained - 0.5).abs()
    return -distance.min(dim=1).values


@torch.no_grad()
def coral_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    """CORAL uncertainty: -min_k |sigmoid(z_k) - 0.5| (marginal nearest-flip).

    CORAL spec §4.4 — confirmed 2026-06-03 over the pmf-margin alternative.
    """
    if logits.dim() != 4:
        raise ValueError(f"logits must be (B, K-1, h, w); got {tuple(logits.shape)}")
    probs = logits.sigmoid()
    return -(probs - 0.5).abs().min(dim=1).values


@torch.no_grad()
def nominal_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    """Nominal uncertainty: 1 - max softmax prob over the K classes.

    Low when the top class is confident, high when the distribution is flat →
    refine the flat regions.
    """
    if logits.dim() != 4:
        raise ValueError(f"logits must be (B, K, h, w); got {tuple(logits.shape)}")
    probs = logits.softmax(dim=1)
    return 1.0 - probs.max(dim=1).values


def ordinal_uncertainty(logits: torch.Tensor, head_type: str = "corn") -> torch.Tensor:
    """Uncertainty routed by head_type (CORAL spec §4.4)."""
    if head_type == "nominal":
        return nominal_uncertainty(logits)
    if head_type == "corn":
        return corn_uncertainty(logits)
    if head_type in ("coral_strict", "coral_relaxed"):
        return coral_uncertainty(logits)
    raise ValueError(
        f"head_type must be one of {sorted(VALID_HEAD_TYPES)}, got {head_type!r}"
    )


@torch.no_grad()
def nearest_sample_long(
    target: torch.Tensor,        # (B, H, W) long
    point_coords: torch.Tensor,  # (B, N, 2) in [0, 1], (y, x)
) -> torch.Tensor:
    """Nearest-neighbour sample an integer target at sub-pixel coordinates.

    Used for picking ground-truth ranks at sampled training points without
    interpolating integer values. Returns shape ``(B, N)``.
    """
    if target.dim() != 3:
        raise ValueError(f"target must be (B, H, W); got {tuple(target.shape)}")
    if point_coords.dim() != 3 or point_coords.shape[-1] != 2:
        raise ValueError(
            f"point_coords must be (B, N, 2); got {tuple(point_coords.shape)}"
        )
    B, H, W = target.shape
    y_idx = (point_coords[..., 0] * H).long().clamp(0, H - 1)  # (B, N)
    x_idx = (point_coords[..., 1] * W).long().clamp(0, W - 1)  # (B, N)
    # Flatten and gather.
    flat = target.reshape(B, H * W)
    linear = y_idx * W + x_idx
    return flat.gather(1, linear)  # (B, N)


class PointRendRefiner(nn.Module):
    """Orchestrator: shared RGBFineEncoder + per-axis PointHead + subdivision.

    Spec §3.2 and §3.6. Training: single non-iterative biased sample on the
    coarse grid (§3.4). Inference: iterative subdivision (§3.3) implemented
    in :meth:`_subdivide`.
    """

    def __init__(
        self,
        *,
        fine_channels: int,
        k_per_axis: tuple[int, ...],
        point_head_fc_dim: int = 256,
        point_head_num_fc: int = 3,
        coarse_pred_each_layer: bool = True,
        subdivision_steps: int = 4,
        points_per_step: int = 2048,
        oversample_k: int = 3,
        importance_beta: float = 0.75,
        head_type: str = "corn",
        strict_bias_ladders: "list | None" = None,
        nominal_bias_per_axis: "list | None" = None,
        build_encoder: bool = True,
    ):
        super().__init__()
        if len(k_per_axis) < 1:
            raise ValueError("k_per_axis must have at least one axis")
        if any(k < 2 for k in k_per_axis):
            raise ValueError(f"each K must be >= 2; got {k_per_axis}")
        self.k_per_axis = tuple(int(k) for k in k_per_axis)
        self.fine_channels = int(fine_channels)
        self.subdivision_steps = int(subdivision_steps)
        self.points_per_step = int(points_per_step)
        self.oversample_k = int(oversample_k)
        self.importance_beta = float(importance_beta)
        self.head_type = str(head_type)

        self.encoder = RGBFineEncoder(out_channels=self.fine_channels) if build_encoder else None
        self.point_heads = nn.ModuleList([
            PointHead(
                fine_channels=self.fine_channels,
                # PointHead's "num_thresholds" is really its output channel
                # count: K for the nominal head, K-1 for ordinal heads.
                num_thresholds=(k if self.head_type == "nominal" else k - 1),
                fc_dim=point_head_fc_dim,
                num_fc=point_head_num_fc,
                coarse_pred_each_layer=coarse_pred_each_layer,
                strict_bias_ladder=(
                    strict_bias_ladders[i] if strict_bias_ladders is not None else None
                ),
                nominal_prior_bias=(
                    nominal_bias_per_axis[i]
                    if nominal_bias_per_axis is not None
                    else (focal_prior_bias() if self.head_type == "nominal" else None)
                ),
            )
            for i, k in enumerate(self.k_per_axis)
        ])

        # Diagnostic captures (eval-time only; overwritten each forward).
        # Per-axis list of per-step point_coords tensors (one entry per
        # subdivision step), and per-axis final point_logits tensor.
        # Populated inside ``_subdivide`` so that the eval loop can read out
        # PointRend selections for the scalar / qualitative diagnostics
        # (spec § 5.2, § 5.4).
        self._last_eval_coords_per_step_per_axis: list[list[torch.Tensor]] = []
        self._last_eval_logits_per_axis: list[torch.Tensor] = []

    def forward(
        self,
        *,
        coarse_axis_logits: list[torch.Tensor],         # list of (B, K-1, 64, 120)
        image: torch.Tensor,                             # (B, 3, H, W)
        target_size: tuple[int, int],                    # (H, W)
        target_rank_per_axis: torch.Tensor | None = None,  # (B, H_t, W_t, num_axes) — training only
        valid_mask: torch.Tensor | None = None,          # (B, H_t, W_t) bool — training only
        fine_features_override: torch.Tensor | None = None,  # for modality probes; None to compute
        zero_modality: str | None = None,                # "rgb" | "coarse" | None — spec § 5.3 probes
    ) -> tuple[list[torch.Tensor], list[dict]]:
        """Returns (axis_logits, sample_records).

        At training: ``sample_records`` is a list per axis with sampled-point
        tensors (for sparse loss). ``axis_logits`` is the refined-at-image-res
        output (inference subdivision STILL RUN so val-time mIoU reflects the
        full pipeline).

        At inference: ``sample_records`` is an empty list per axis.

        ``fine_features_override`` is used by the modality probes — pass a
        zeros tensor of the right shape to ablate the RGB path.

        ``zero_modality`` provides a higher-level shortcut for the spec §5.3
        modality probes: ``"rgb"`` zeros the RGB fine features; ``"coarse"``
        zeros the per-axis coarse logits. Equivalent to calling
        ``zero_modality_inputs`` from ``roadseg.pointrend_diagnostics``.
        """
        if len(coarse_axis_logits) != len(self.k_per_axis):
            raise ValueError(
                f"got {len(coarse_axis_logits)} coarse logits; "
                f"expected {len(self.k_per_axis)} (one per axis)"
            )

        # 1. Shared RGB encoder once per image.
        if fine_features_override is not None:
            fine_features = fine_features_override
        else:
            fine_features = self.encoder(image)        # (B, fine_channels, H/4, W/4)

        # Modality-probe overrides (spec § 5.3). Done here so the same forward
        # path is used for the probe passes as for the main eval pass.
        if zero_modality == "rgb":
            fine_features = torch.zeros_like(fine_features)
        elif zero_modality == "coarse":
            coarse_axis_logits = [torch.zeros_like(c) for c in coarse_axis_logits]
        elif zero_modality is not None:
            raise ValueError(
                f"zero_modality must be 'rgb', 'coarse', or None; got {zero_modality!r}"
            )

        # Reset diagnostic captures so stale axes from previous forwards
        # cannot leak. Sized to ``len(self.k_per_axis)`` and refilled inside
        # ``_subdivide``.
        self._last_eval_coords_per_step_per_axis = [
            [] for _ in range(len(self.k_per_axis))
        ]
        self._last_eval_logits_per_axis = [None for _ in range(len(self.k_per_axis))]

        axis_logits: list[torch.Tensor] = []
        sample_records: list[dict] = []
        for axis_idx, (coarse, K) in enumerate(zip(coarse_axis_logits, self.k_per_axis)):
            head = self.point_heads[axis_idx]
            record: dict = {}

            if self.training:
                # Single biased sample on the coarse grid.
                unc_map = ordinal_uncertainty(coarse, self.head_type)  # (B, h, w)
                # valid_mask may be at the target (H, W) resolution; downsample
                # to the coarse (h, w) so each candidate's validity can be
                # sampled correctly.
                if valid_mask is not None:
                    coarse_valid = torch.nn.functional.interpolate(
                        valid_mask.float().unsqueeze(1),
                        size=unc_map.shape[-2:],
                        mode="nearest",
                    ).squeeze(1).bool()
                else:
                    coarse_valid = None
                point_coords = sample_biased_points(
                    unc_map,
                    N=self.points_per_step,
                    k=self.oversample_k,
                    beta=self.importance_beta,
                    valid_mask=coarse_valid,
                )                                               # (B, N, 2)
                fine_at_pts = point_sample(fine_features, point_coords)
                coarse_at_pts = point_sample(coarse, point_coords)
                point_logits = head(fine_at_pts, coarse_at_pts)  # (B, K-1, N)

                # Sample ground truth at those coords (long, nearest).
                if target_rank_per_axis is None or valid_mask is None:
                    raise ValueError(
                        "training mode requires target_rank_per_axis and valid_mask"
                    )
                tgt = target_rank_per_axis[..., axis_idx].contiguous()  # (B, H_t, W_t)
                point_target_rank = nearest_sample_long(tgt, point_coords)
                point_valid_long = nearest_sample_long(valid_mask.long(), point_coords)
                record = {
                    "point_coords": point_coords,
                    "point_logits": point_logits,
                    "point_target_rank": point_target_rank,
                    "point_valid": point_valid_long.bool(),
                }
            sample_records.append(record)

            # Inference-style subdivision is ALWAYS run so that the returned
            # axis_logits reflects the refined output at image resolution
            # (used for val/* mIoU during both training-step-val and inference).
            refined = self._subdivide(
                coarse_logits=coarse,
                fine_features=fine_features,
                point_head=head,
                target_size=target_size,
                axis_idx=axis_idx,
                valid_mask=valid_mask,
            )
            axis_logits.append(refined)
        return axis_logits, sample_records

    @torch.no_grad()
    def _subdivide(
        self,
        *,
        coarse_logits: torch.Tensor,    # (B, K-1, h, w)
        fine_features: torch.Tensor,    # (B, fine_channels, H/4, W/4)
        point_head: nn.Module,
        target_size: tuple[int, int],
        axis_idx: int,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Iterative subdivision per paper §3.1, Inference.

        Each step:
          1. bilinear-upsample current logits ×2;
          2. compute uncertainty;
          3. (NEW if ``valid_mask`` is provided) nearest-upsample validity
             to the current grid and mask uncertainty at invalid positions
             to ``-inf`` so they are never picked by topk;
          4. select N most uncertain points;
          5. bilinear-sample fine_features and current_logits at those coords;
          6. MLP forward → new logits at those N points;
          7. scatter-overwrite the upsampled grid at those coords.
        After all steps, bilinear-interpolate to the exact target_size.

        ``axis_idx`` is used to write per-axis diagnostic captures
        (``_last_eval_coords_per_step_per_axis`` and
        ``_last_eval_logits_per_axis``) consumed by the eval loop for the
        PointRend scalar / qualitative diagnostics (spec § 5.2, § 5.4).
        """
        current = coarse_logits
        N = self.points_per_step

        per_step_coords: list[torch.Tensor] = []
        last_point_logits: torch.Tensor | None = None
        for _ in range(self.subdivision_steps):
            # 1. ×2 bilinear upsample
            current = F.interpolate(
                current, scale_factor=2, mode="bilinear", align_corners=False,
            )
            B, C, h, w = current.shape
            # 2. uncertainty
            unc_map = ordinal_uncertainty(current, self.head_type)  # (B, h, w)
            # 3. (optional) mask invalid positions to -inf so topk never picks
            # padded pixels for refinement.
            if valid_mask is not None:
                vm = F.interpolate(
                    valid_mask.float().unsqueeze(1),
                    size=(h, w),
                    mode="nearest",
                ).squeeze(1).bool()
                unc_map = unc_map.masked_fill(~vm, float("-inf"))
            # 4. topk most uncertain on this grid
            flat_unc = unc_map.reshape(B, h * w)
            n_pick = min(N, h * w)
            point_indices = flat_unc.topk(n_pick, dim=1).indices  # (B, n_pick)
            # Pixel-center coords for the picked indices (matches align_corners=False).
            y_pix = (point_indices // w).float() + 0.5
            x_pix = (point_indices %  w).float() + 0.5
            point_coords = torch.stack(
                [y_pix / h, x_pix / w], dim=-1
            )  # (B, n_pick, 2) in [0, 1], (y, x)
            # 4. bilinear samples
            fine_at_pts = point_sample(fine_features, point_coords)   # (B, fine_ch, n_pick)
            coarse_at_pts = point_sample(current, point_coords)       # (B, K-1, n_pick)
            # 5. MLP forward
            point_logits = point_head(fine_at_pts, coarse_at_pts)     # (B, K-1, n_pick)
            # 6. scatter overwrite
            current = current.reshape(B, C, h * w)
            scatter_idx = point_indices.unsqueeze(1).expand(-1, C, -1)
            current = current.scatter(2, scatter_idx, point_logits).reshape(B, C, h, w)

            # Diagnostic capture: record per-step selected coords and final logits.
            per_step_coords.append(point_coords.detach())
            last_point_logits = point_logits.detach()

        # Persist diagnostic captures for this axis. ``forward`` resets these
        # lists to the correct length before iterating axes, so direct
        # indexing is safe.
        self._last_eval_coords_per_step_per_axis[axis_idx] = per_step_coords
        self._last_eval_logits_per_axis[axis_idx] = last_point_logits

        # Final bilinear-resize to exact target_size (handles non-power-of-2 ratios).
        return F.interpolate(
            current, size=target_size, mode="bilinear", align_corners=False,
        )
