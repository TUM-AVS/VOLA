"""GT-boundary bands + Phase-0 gate metrics.

Per axis: boundary-band mIoU at several radii, interior mIoU (complement of
the widest band), and size-binned tiny-instance recall. Used in-loop by the
val pass and offline by analysis/boundary_gate_scoreboard.py.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

TINY_BINS: tuple[tuple[int, int], ...] = ((0, 100), (100, 1000), (1000, 10**9))


def rank_boundary(rank_map: torch.Tensor) -> torch.Tensor:
    """4-neighbor discontinuity of an integer map. (B, H, W) -> bool (B, H, W).

    Marks BOTH pixels of every unequal pair, as torch ops on GPU.
    """
    b = torch.zeros_like(rank_map, dtype=torch.bool)
    ud = rank_map[:, 1:, :] != rank_map[:, :-1, :]
    lr = rank_map[:, :, 1:] != rank_map[:, :, :-1]
    b[:, 1:, :] |= ud
    b[:, :-1, :] |= ud
    b[:, :, 1:] |= lr
    b[:, :, :-1] |= lr
    return b


def dilate_band(boundary: torch.Tensor, radius: int) -> torch.Tensor:
    """Dilate a bool map by ``radius`` px per side via max_pool2d(2r+1)."""
    if radius <= 0:
        return boundary
    return (
        F.max_pool2d(
            boundary.float().unsqueeze(1),
            kernel_size=2 * radius + 1, stride=1, padding=radius,
        ).squeeze(1) > 0
    )


class GateMetricAccumulator:
    """Accumulates per-rank inter/union inside GT-boundary bands + interior.

    Bands are built from the GT rank map of ONE axis. ``interior`` is the
    complement of the widest band. mIoU = macro over ranks present in the
    region (GT-present skip, matching the existing val convention).
    """

    def __init__(self, K: int, radii: tuple[int, ...] = (5, 10, 20, 50)):
        self.K = int(K)
        self.radii = tuple(int(r) for r in radii)
        regions = [f"r{r}" for r in self.radii] + ["interior"]
        self._inter = {reg: torch.zeros(self.K, dtype=torch.int64) for reg in regions}
        self._union = {reg: torch.zeros(self.K, dtype=torch.int64) for reg in regions}
        self._tcount = {reg: torch.zeros(self.K, dtype=torch.int64) for reg in regions}

    @torch.no_grad()
    def update(self, *, pred: torch.Tensor, tgt: torch.Tensor, valid: torch.Tensor) -> None:
        boundary = rank_boundary(tgt)
        widest = None
        for r in self.radii:
            band = dilate_band(boundary, r) & valid
            self._accum(f"r{r}", pred, tgt, band)
            widest = band if r == max(self.radii) else widest
        self._accum("interior", pred, tgt, valid & ~widest)

    def _accum(self, region: str, pred, tgt, mask) -> None:
        for k in range(self.K):
            pk = (pred == k) & mask
            tk = (tgt == k) & mask
            self._inter[region][k] += (pk & tk).sum().cpu()
            self._union[region][k] += (pk | tk).sum().cpu()
            self._tcount[region][k] += tk.sum().cpu()

    def finalize(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for region in self._inter:
            inter = self._inter[region].float()
            union = self._union[region].float().clamp_min(1)
            present = self._tcount[region] > 0
            key = f"boundary_miou_{region}" if region != "interior" else "interior_miou"
            out[key] = float((inter[present] / union[present]).mean().item()) if bool(
                present.any()) else float("nan")
        return out


@torch.no_grad()
def tiny_instance_update(
    stats: dict, *, pred: torch.Tensor, tgt: torch.Tensor,
    valid: torch.Tensor, K: int, bins=TINY_BINS,
) -> None:
    """Connected-component recall, size-binned, over nonzero GT ranks.

    An instance counts as "hit" when >= 50% of its pixels carry the correct
    predicted rank. CPU/scipy; intended for the once-per-epoch val pass.
    stats keys: (bin_idx, "total") and (bin_idx, "hit").
    """
    from scipy import ndimage

    p = pred.cpu().numpy()
    t = tgt.cpu().numpy()
    v = valid.cpu().numpy()
    for b in range(t.shape[0]):
        for r in range(1, K):
            comp, n = ndimage.label((t[b] == r) & v[b])
            for ci in range(1, n + 1):
                m = comp == ci
                area = int(m.sum())
                hit = (p[b][m] == r).mean() >= 0.5
                for bi, (lo, hi) in enumerate(bins):
                    if lo <= area < hi:
                        stats[(bi, "total")] = stats.get((bi, "total"), 0) + 1
                        stats[(bi, "hit")] = stats.get((bi, "hit"), 0) + int(hit)
                        break
