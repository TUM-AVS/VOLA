"""Diagnostics for the PointRend refiner (spec 2026-05-22 § 5).

Three families of diagnostics:
  - scalar reductions (this file: ``corn_axis_scalars``);
  - modality probes (``modality_probe_miou``);
  - qualitative panels (``qualitative_panels``).

The ``corn_*`` names are the established API; both ``corn_axis_scalars`` and
``qualitative_panels`` are now head_type-routed (``head_type`` kwarg). For
CORN they use the chained cumprod of threshold probabilities; for CORAL they
use the marginal sigmoid per threshold.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from roadseg.pointrend_refiner import ordinal_uncertainty, point_sample


def _threshold_probs(logits: torch.Tensor, head_type: str, dim: int = 1) -> torch.Tensor:
    """P(rank > k) per threshold: chained cumprod for CORN, marginal sigmoid for CORAL."""
    probs = logits.sigmoid()
    if head_type == "corn":
        return probs.cumprod(dim=dim)
    return probs


def _rank_from_logits(logits: torch.Tensor, head_type: str, dim: int = 1) -> torch.Tensor:
    """Per-pixel hard rank. argmax for nominal; threshold-count (>=0.5) for ordinal."""
    if head_type == "nominal":
        return logits.argmax(dim=dim)
    return (_threshold_probs(logits, head_type, dim=dim) >= 0.5).sum(dim=dim)


@torch.no_grad()
def corn_axis_scalars(
    *,
    coarse_logits: torch.Tensor,   # (B, K-1, h, w)
    refined_logits: torch.Tensor,  # (B, K-1, H, W) — final, image-res
    point_coords: torch.Tensor,    # (B, N, 2) — inference-selected coords
    point_logits: torch.Tensor,    # (B, K-1, N) — refined MLP outputs at those coords
    head_type: str = "corn",
) -> dict[str, torch.Tensor]:
    """Per-axis scalar diagnostics (spec § 5.2).

    Returns a dict of 0-d tensors with keys::

        mean_unc, p50_unc, p95_unc, p99_unc, frac_unc_lt_0.1
        weakest_threshold_hist_k_{0..K-2}
        selected_mean_unc
        n_flipped
        mean_abs_logit_delta

    For ``head_type="nominal"`` the rank is the per-pixel argmax. There are no
    thresholds, so the threshold-specific keys change: ``frac_unc_lt_0.1``
    becomes ``frac_unc_gt_0.5`` (fraction of pixels whose top-class softmax prob
    is below 0.5, since nominal uncertainty = 1 - max prob in [0, 1)), and the
    ``weakest_threshold_hist_k_*`` keys become ``runnerup_hist_k_{0..K-1}``
    (histogram of the 2nd-highest-logit class per pixel).
    """
    is_nominal = head_type == "nominal"

    # Uncertainty distribution on the refined logits.
    unc_map = ordinal_uncertainty(refined_logits, head_type)        # (B, H, W)
    flat = unc_map.flatten()
    mean_unc = flat.mean()
    p50_unc = flat.quantile(0.5)
    p95_unc = flat.quantile(0.95)
    p99_unc = flat.quantile(0.99)
    if is_nominal:
        # Nominal uncertainty = 1 - max softmax prob in [0, 1); > 0.5 ↔ top
        # class below 0.5.
        frac_unc = {"frac_unc_gt_0.5": (flat > 0.5).float().mean()}
    else:
        # "frac < -0.1 of distance" ↔ |chained - 0.5| < 0.1 ↔ -|.| > -0.1.
        frac_unc = {"frac_unc_lt_0.1": (flat > -0.1).float().mean()}

    if is_nominal:
        # Runner-up-class histogram (per pixel, the 2nd-highest-logit class).
        K = refined_logits.shape[1]
        runnerup = refined_logits.topk(2, dim=1).indices[:, 1]   # (B, H, W) in [0, K-1]
        hist = {f"runnerup_hist_k_{k}": (runnerup == k).sum() for k in range(K)}
    else:
        # Weakest-threshold-k histogram (per pixel, which threshold is closest to 0.5).
        K_minus_1 = refined_logits.shape[1]
        chained = _threshold_probs(refined_logits, head_type)
        dist = (chained - 0.5).abs()
        weakest_k = dist.argmin(dim=1)                 # (B, H, W) in [0, K-2]
        hist = {f"weakest_threshold_hist_k_{k}": (weakest_k == k).sum() for k in range(K_minus_1)}

    # Selected-point uncertainty (sanity check that topk is working).
    selected_unc = point_sample(unc_map.unsqueeze(1), point_coords).squeeze(1)  # (B, N)
    selected_mean_unc = selected_unc.mean()

    # Refinement effect at selected coords: refined - bilinear coarse logit.
    coarse_at_pts = point_sample(coarse_logits, point_coords)                   # (B, C, N)
    abs_delta = (point_logits - coarse_at_pts).abs().mean()
    # n_flipped: pixels whose decoded rank differs between refined and bilinear-upsampled coarse.
    coarse_rank = _rank_from_logits(coarse_at_pts, head_type)    # (B, N)
    refined_rank = _rank_from_logits(point_logits, head_type)    # (B, N)
    n_flipped = (coarse_rank != refined_rank).sum()

    out = {
        "mean_unc": mean_unc,
        "p50_unc": p50_unc,
        "p95_unc": p95_unc,
        "p99_unc": p99_unc,
        "selected_mean_unc": selected_mean_unc,
        "mean_abs_logit_delta": abs_delta,
        "n_flipped": n_flipped,
        **frac_unc,
        **hist,
    }
    return out


def zero_modality_inputs(
    fine_features: torch.Tensor,
    coarse_axis_logits: list[torch.Tensor],
    *,
    modality: str,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Return ``(fine, coarse_list)`` with the named modality replaced by zeros.

    ``modality="rgb"`` zeros ``fine_features`` (the RGBFineEncoder output).
    ``modality="coarse"`` zeros every tensor in ``coarse_axis_logits``.
    Used by ``modality_probe_miou`` (spec §5.3) to forward through the
    refiner with one modality ablated and measure the resulting mIoU drop.

    Other modality strings raise ``ValueError``.
    """
    if modality == "rgb":
        return torch.zeros_like(fine_features), [c.clone() for c in coarse_axis_logits]
    if modality == "coarse":
        return fine_features.clone(), [torch.zeros_like(c) for c in coarse_axis_logits]
    raise ValueError(f"unknown modality {modality!r}; expected 'rgb' or 'coarse'")


@torch.no_grad()
def qualitative_panels(
    *,
    rgb: torch.Tensor,                                 # (3, H, W) in [0, 1]
    coarse_logits: torch.Tensor,                       # (K-1, h, w)
    refined_logits: torch.Tensor,                      # (K-1, H, W)
    selected_coords_per_step: list[torch.Tensor],      # list of (N_step, 2) per subdivision step
    head_type: str = "corn",
) -> dict[str, torch.Tensor]:
    """6-panel composite for one image, one axis (spec §5.4).

    Returns raw tensors; the caller (training.py) is responsible for
    rendering them into RGB images with the existing axis_colormap_ranges
    from ``roadseg.qualitative``.

    Panels:
      A: rgb                       — (3, H, W) reference
      B: coarse_rank               — (H, W) coarse predicted rank, bilinear-upsampled
      C: uncertainty               — (H, W) uncertainty heatmap
      D: selected_points_overlay   — list per step of (N, 2) sub-pixel coords; rendering done by the caller
      E: weakest_threshold_k       — (H, W) per-pixel argmin chained-prob threshold
      F: rank_delta                — (H, W) refined_rank - bilinear_coarse_rank (signed)

    For ``head_type="nominal"`` the rank is the per-pixel argmax, and panel E
    (``weakest_threshold_k``) holds the 2nd-highest-logit (runner-up) class
    rather than a threshold index.
    """
    is_nominal = head_type == "nominal"
    H, W = refined_logits.shape[-2:]

    # B: coarse_rank, upsampled.
    coarse_up = F.interpolate(
        coarse_logits.unsqueeze(0), size=(H, W),
        mode="bilinear", align_corners=False,
    )[0]
    coarse_rank = _rank_from_logits(coarse_up, head_type, dim=0)             # (H, W)

    # C: uncertainty.
    unc = ordinal_uncertainty(refined_logits.unsqueeze(0), head_type)[0]       # (H, W)

    # E: weakest threshold k (nominal: runner-up class).
    if is_nominal:
        weakest_k = refined_logits.topk(2, dim=0).indices[1]    # (H, W) in [0, K-1]
    else:
        refined_chained = _threshold_probs(refined_logits, head_type, dim=0)
        weakest_k = (refined_chained - 0.5).abs().argmin(dim=0)  # (H, W)

    # F: rank_delta.
    refined_rank = _rank_from_logits(refined_logits, head_type, dim=0)        # (H, W)
    rank_delta = refined_rank.long() - coarse_rank.long()

    return {
        "rgb": rgb,
        "coarse_rank": coarse_rank,
        "uncertainty": unc,
        "selected_points_overlay": selected_coords_per_step,
        "weakest_threshold_k": weakest_k,
        "rank_delta": rank_delta,
    }
