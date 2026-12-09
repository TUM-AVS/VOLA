"""Per-pixel rank-prediction heads, with their training loss and decode.

One module per ``head_type``. A head turns decoder features into per-pixel
logits:
  - "nominal": K class logits (unordered; argmax decode).
  - "corn" / "coral_relaxed": K-1 independent threshold logits.
  - "coral_strict": a shared score plus a learned, ordered bias ladder.

It also owns the math on those logits: the CORN / CORAL / nominal losses and the
head_type-routed decode (``rank_predict`` / ``soft_rank``). The "nominal" head is
the non-ordinal baseline kept here for comparison.

CORN reference: Shi, Cao & Raschka (2023). CORAL reference: Cao, Mirjalili &
Raschka (2020).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_VALID_VARIANTS = {"focal", "margin"}


def _per_threshold_loss(
    logit_k: torch.Tensor,
    bce_target: torch.Tensor,
    variant: str,
    focal_gamma: float,
    margin: float,
) -> torch.Tensor:
    """Return per-pixel pre-mask, pre-weight loss for one CORN threshold."""
    if variant == "focal":
        bce = F.binary_cross_entropy_with_logits(
            logit_k, bce_target, reduction="none",
        )
        if focal_gamma == 0.0:
            return bce
        # p_t = sigmoid((2t - 1) * z) — probability of the correct side.
        signed = (2.0 * bce_target - 1.0) * logit_k
        p_t = torch.sigmoid(signed).clamp(min=1e-6, max=1.0 - 1e-6)
        return (1.0 - p_t).pow(focal_gamma) * bce
    if variant == "margin":
        signed = (2.0 * bce_target - 1.0) * logit_k
        shifted = signed - float(margin)
        # -log sigmoid(shifted) = softplus(-shifted)  (numerically stable).
        return F.softplus(-shifted)
    raise ValueError(
        f"variant must be one of {sorted(_VALID_VARIANTS)}, got {variant!r}"
    )


def corn_loss(
    logits: torch.Tensor,
    target_rank: torch.Tensor,
    valid_mask: torch.Tensor,
    K: int,
    *,
    class_weights: torch.Tensor | None = None,
    variant: str = "focal",
    focal_gamma: float = 0.0,
    margin: float = 0.0,
    mask_conditional: bool = True,
    return_parts: bool = False,
) -> torch.Tensor:
    """CORN loss with chained conditional masking, reweighting, and a
    per-pixel modulation chosen by ``variant``.

    Args:
        logits: ``(B, K-1, H, W)``.
        target_rank: ``(B, H, W)`` int in ``[0, K-1]``.
        valid_mask: ``(B, H, W)`` bool.
        K: number of distinct ranks on this axis.
        class_weights: optional ``(K,)`` float; per-pixel weight gathered
            from target_rank, ALWAYS applied when set (independent of variant).
        variant: ``"focal"`` (default) or ``"margin"``.
        focal_gamma: used by ``variant="focal"``. 0 ⇒ plain BCE.
        margin: used by ``variant="margin"``. 0 ⇒ plain signed BCE.
        mask_conditional: True (default) = CORN chained conditioning; False =
            CORAL — every gate trains on every valid pixel.

    Returns:
        Scalar loss. Zero when ``valid_mask.sum() == 0``.
    """
    if variant not in _VALID_VARIANTS:
        raise ValueError(
            f"variant must be one of {sorted(_VALID_VARIANTS)}, got {variant!r}"
        )
    if focal_gamma < 0:
        raise ValueError(f"focal_gamma must be >= 0, got {focal_gamma}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if logits.shape[1] != K - 1:
        raise ValueError(f"logits has {logits.shape[1]} channels; expected K-1 = {K - 1}.")
    if logits.shape[0] != target_rank.shape[0] or logits.shape[-2:] != target_rank.shape[-2:]:
        raise ValueError(
            f"shape mismatch: logits {tuple(logits.shape)} vs target {tuple(target_rank.shape)}"
        )
    if class_weights is not None:
        if class_weights.shape != (K,):
            raise ValueError(
                f"class_weights must be shape (K={K},), got {tuple(class_weights.shape)}"
            )
        class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)

    if valid_mask.sum().item() == 0:
        z = logits.new_zeros(())
        return (z, z) if return_parts else z

    if class_weights is not None:
        clamped_target = target_rank.clamp(min=0, max=K - 1)
        pixel_weight = class_weights[clamped_target]  # (B, H, W)
    else:
        pixel_weight = torch.ones_like(target_rank, dtype=logits.dtype)

    total_num = logits.new_zeros(())
    total_den = logits.new_zeros(())
    for k in range(K - 1):
        if mask_conditional:
            conditional = valid_mask & (target_rank >= k)
        else:
            conditional = valid_mask
        if not conditional.any():
            continue
        bce_target = (target_rank >= (k + 1)).to(logits.dtype)
        logit_k = logits[:, k]
        per_pixel = _per_threshold_loss(
            logit_k=logit_k,
            bce_target=bce_target,
            variant=variant,
            focal_gamma=focal_gamma,
            margin=margin,
        )
        mask_f = conditional.to(logits.dtype)
        weighted = per_pixel * pixel_weight * mask_f
        total_num = total_num + weighted.sum()
        total_den = total_den + (pixel_weight * mask_f).sum()

    if return_parts:
        return total_num, total_den
    return total_num / total_den.clamp_min(1.0)


def corn_denominator(
    target_rank: torch.Tensor,
    valid_mask: torch.Tensor,
    K: int,
    *,
    class_weights: torch.Tensor | None = None,
    mask_conditional: bool = True,
) -> torch.Tensor:
    """Scalar denominator that ``corn_loss`` divides by (its ``total_den``),
    computed WITHOUT logits so a forward-free pre-scan can pool it across a
    gradient-accumulation window. Mirrors ``corn_loss``'s denominator exactly
    when computed in float32 (sum over thresholds of the conditional,
    class-weighted valid count).
    """
    device = target_rank.device
    if class_weights is not None:
        clamped = target_rank.clamp(min=0, max=K - 1)
        pixel_weight = class_weights.to(device=device, dtype=torch.float32)[clamped]
    else:
        pixel_weight = torch.ones_like(target_rank, dtype=torch.float32)
    den = torch.zeros((), dtype=torch.float32, device=device)
    for k in range(K - 1):
        conditional = (valid_mask & (target_rank >= k)) if mask_conditional else valid_mask
        den = den + (pixel_weight * conditional.to(torch.float32)).sum()
    return den


def nominal_focal_loss(
    logits: torch.Tensor,
    target_rank: torch.Tensor,
    valid_mask: torch.Tensor,
    K: int,
    *,
    alpha: float = 0.5,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal one-hot BCE for a nominal (unordered) K-way head.

    Each of the K classes is an independent sigmoid; the target is one-hot at
    the true rank. Per-channel focal weighting uses ``alpha`` (positive class)
    / ``1-alpha`` (negatives) and ``(1 - p_t)^gamma``. Reduction is the
    weighted mean over (valid pixel x K channel), matching ``corn_loss``'s
    pixel x gate scale so the existing axis loss weights stay comparable.

    Args:
        logits: ``(B, K, H, W)``.
        target_rank: ``(B, H, W)`` int in ``[0, K-1]``.
        valid_mask: ``(B, H, W)`` bool.
        K: number of classes on this axis.
        alpha: positive-class weight in ``[0, 1]`` (0.5 = neutral).
        gamma: focal focusing exponent (>= 0; 0 = plain BCE).
        class_weights: optional ``(K,)``; per-pixel weight gathered from the
            true rank, applied to all K channels of that pixel. ``None`` = no
            reweighting (the run passes none).

    Returns:
        Scalar loss. Zero when ``valid_mask.sum() == 0``.
    """
    if logits.shape[1] != K:
        raise ValueError(f"logits has {logits.shape[1]} channels; expected K = {K}.")
    if logits.shape[0] != target_rank.shape[0] or logits.shape[-2:] != target_rank.shape[-2:]:
        raise ValueError(
            f"shape mismatch: logits {tuple(logits.shape)} vs target {tuple(target_rank.shape)}"
        )
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if class_weights is not None:
        if class_weights.shape != (K,):
            raise ValueError(
                f"class_weights must be shape (K={K},), got {tuple(class_weights.shape)}"
            )
        class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)

    if valid_mask.sum().item() == 0:
        return logits.new_zeros(())

    clamped = target_rank.clamp(min=0, max=K - 1)
    onehot = F.one_hot(clamped, num_classes=K)                 # (B, *, K)
    onehot = onehot.permute(0, -1, *range(1, onehot.dim() - 1)).to(logits.dtype)  # (B, K, *)

    bce = F.binary_cross_entropy_with_logits(logits, onehot, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * onehot + (1.0 - p) * (1.0 - onehot)
    alpha_t = alpha * onehot + (1.0 - alpha) * (1.0 - onehot)
    focal = alpha_t * (1.0 - p_t).pow(gamma) * bce             # (B, K, *)

    if class_weights is not None:
        pixel_w = class_weights[clamped]                       # (B, *spatial)
    else:
        pixel_w = torch.ones_like(clamped, dtype=logits.dtype)
    w = pixel_w.unsqueeze(1)                                   # (B, 1, *spatial)
    mask = valid_mask.unsqueeze(1).to(logits.dtype)            # (B, 1, *spatial)

    num = (focal * w * mask).sum()
    den = (w * mask).sum() * K
    return num / den.clamp_min(1.0)


def nominal_focal_loss_sparse(
    point_logits: torch.Tensor,
    point_target_rank: torch.Tensor,
    point_valid: torch.Tensor,
    K: int,
    *,
    alpha: float = 0.5,
    gamma: float = 2.0,
    class_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse-point nominal focal loss. Reshapes (B, K, N) -> (B, K, N, 1) and
    forwards to ``nominal_focal_loss`` with the same kwargs."""
    return nominal_focal_loss(
        logits=point_logits.unsqueeze(-1),
        target_rank=point_target_rank.unsqueeze(-1),
        valid_mask=point_valid.unsqueeze(-1),
        K=K,
        alpha=alpha,
        gamma=gamma,
        class_weights=class_weights,
    )


def expected_rank_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """E[rank] = sum_k P(rank >= k) = sum_k cumprod_j sigmoid(logit_{j-1})."""
    probs = torch.sigmoid(logits)
    chained = torch.cumprod(probs, dim=1)
    return chained.sum(dim=1)


def corn_class_predict(logits: torch.Tensor) -> torch.Tensor:
    """Hard rank = count of chained probabilities >= 0.5."""
    probs = torch.sigmoid(logits)
    chained = torch.cumprod(probs, dim=1)
    return (chained >= 0.5).sum(dim=1)


VALID_HEAD_TYPES = {"corn", "coral_strict", "coral_relaxed", "nominal"}


def coral_class_predict(logits: torch.Tensor) -> torch.Tensor:
    """CORAL hard rank = count of marginal sigmoids >= 0.5 (no cumprod).

    Repo convention >= 0.5 matches ``corn_class_predict``; exact 0.5 is
    measure-zero (the official coral-pytorch uses strict >).
    """
    return (torch.sigmoid(logits) >= 0.5).sum(dim=1)


def coral_expected_rank(logits: torch.Tensor) -> torch.Tensor:
    """E[rank] = sum_k P(rank > k) = sum_k sigmoid(z_k) for marginal heads."""
    return torch.sigmoid(logits).sum(dim=1)


def coral_prefix_predict(logits: torch.Tensor) -> torch.Tensor:
    """Prefix-count fallback decode (CORAL spec §4.3): rank = first k with
    sigma(z_k) < 0.5. For monotone marginals this equals the plain count;
    they differ only on relaxed heads with violations. NOT wired to a runtime
    flag yet — pre-registered contingency, activated only if the
    mono-violation monitor trips (spec §9)."""
    below = torch.sigmoid(logits) < 0.5                     # (B, K-1, ...)
    K_minus_1 = logits.shape[1]
    first = torch.where(
        below.any(dim=1),
        below.float().argmax(dim=1),
        torch.full_like(below[:, 0], K_minus_1, dtype=torch.long),
    )
    return first


def rank_predict(logits: torch.Tensor, head_type: str = "corn") -> torch.Tensor:
    """Hard decode routed by head_type (CORAL spec §4.3)."""
    if head_type == "nominal":
        return logits.argmax(dim=1)
    if head_type == "corn":
        return corn_class_predict(logits)
    if head_type in ("coral_strict", "coral_relaxed"):
        return coral_class_predict(logits)
    raise ValueError(f"head_type must be one of {sorted(VALID_HEAD_TYPES)}, got {head_type!r}")


def soft_rank(logits: torch.Tensor, head_type: str = "corn") -> torch.Tensor:
    """Soft expected-rank decode routed by head_type (qualitative panels)."""
    if head_type == "nominal":
        K = logits.shape[1]
        ranks = torch.arange(K, device=logits.device, dtype=logits.dtype)
        probs = logits.softmax(dim=1)
        return (probs * ranks.view(1, K, *([1] * (logits.dim() - 2)))).sum(dim=1)
    if head_type == "corn":
        return expected_rank_from_logits(logits)
    if head_type in ("coral_strict", "coral_relaxed"):
        return coral_expected_rank(logits)
    raise ValueError(f"head_type must be one of {sorted(VALID_HEAD_TYPES)}, got {head_type!r}")


def coral_monotonicity_penalty(
    logits: torch.Tensor, valid_mask: torch.Tensor,
) -> torch.Tensor:
    """coral_relaxed soft ordinality: mean over valid pixels x adjacent pairs of
    relu(z_{k+1} - z_k). Zero for monotone (non-increasing) logits.

    logits: (B, K-1, *spatial); valid_mask: (B, *spatial) bool.
    """
    if logits.shape[1] < 2:
        return logits.new_zeros(())
    viol = F.relu(logits[:, 1:] - logits[:, :-1])          # (B, K-2, *spatial)
    mask = valid_mask.unsqueeze(1).to(viol.dtype)          # (B, 1, *spatial)
    num = (viol * mask).sum()
    den = (mask.sum() * viol.shape[1]).clamp_min(1.0)
    return num / den


def corn_loss_sparse(
    point_logits: torch.Tensor,
    point_target_rank: torch.Tensor,
    point_valid: torch.Tensor,
    K: int,
    *,
    class_weights: torch.Tensor | None = None,
    variant: str = "focal",
    focal_gamma: float = 0.0,
    margin: float = 0.0,
    mask_conditional: bool = True,
) -> torch.Tensor:
    """Sparse-point CORN loss. Reshapes (B, K-1, N) into (B, K-1, N, 1) and
    forwards to ``corn_loss`` with the same kwarg surface."""
    return corn_loss(
        logits=point_logits.unsqueeze(-1),               # (B, K-1, N, 1)
        target_rank=point_target_rank.unsqueeze(-1),     # (B, N, 1)
        valid_mask=point_valid.unsqueeze(-1),            # (B, N, 1)
        K=K,
        class_weights=class_weights,
        variant=variant,
        focal_gamma=focal_gamma,
        margin=margin,
        mask_conditional=mask_conditional,
    )


NOMINAL_PRIOR_PROB = 0.01


def focal_prior_bias(prior_prob: float = NOMINAL_PRIOR_PROB) -> float:
    """RetinaNet focal-loss bias init: start sigmoid at p=prior_prob."""
    return -math.log((1.0 - prior_prob) / prior_prob)


class CoralStrictHead2d(nn.Module):
    """z_k(x) = w·x + b_k — shared 1x1 score conv (no bias) + bias ladder.

    Ladder init is coral-pytorch's preinit_bias: arange(K-1, 0, -1)/(K-1),
    strictly decreasing in (0, 1].
    """

    def __init__(self, in_channels: int, k: int):
        super().__init__()
        if k < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        self.k = int(k)
        self.score = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        self.bias_ladder = nn.Parameter(
            torch.arange(k - 1, 0, -1).float() / (k - 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.score(x) + self.bias_ladder.view(1, -1, 1, 1)


def make_axis_head(
    head_type: str,
    in_channels: int,
    k: int,
    nominal_bias_init: "torch.Tensor | None" = None,
) -> nn.Module:
    """Build one axis head. Ordinal heads emit (B, K-1, H, W) thresholds;
    the nominal head emits (B, K, H, W) class logits."""
    if head_type == "nominal":
        conv = nn.Conv2d(in_channels, k, kernel_size=1)
        if nominal_bias_init is not None:
            if nominal_bias_init.numel() != k:
                raise ValueError(
                    f"nominal_bias_init must have {k} entries, got {nominal_bias_init.numel()}"
                )
            with torch.no_grad():
                conv.bias.copy_(nominal_bias_init.to(conv.bias.dtype))
        else:
            nn.init.constant_(conv.bias, focal_prior_bias())   # flat fallback
        return conv
    if head_type in ("corn", "coral_relaxed"):
        return nn.Conv2d(in_channels, k - 1, kernel_size=1)
    if head_type == "coral_strict":
        return CoralStrictHead2d(in_channels, k)
    raise ValueError(
        f"head_type must be one of {sorted(VALID_HEAD_TYPES)}, got {head_type!r}"
    )


def strict_bias_min_gap(head: CoralStrictHead2d) -> float:
    """min(b_k - b_{k+1}); negative => the ladder is disordered (spec §4.6)."""
    b = head.bias_ladder.detach()
    if b.numel() < 2:
        return float("inf")
    return float((b[:-1] - b[1:]).min().item())
