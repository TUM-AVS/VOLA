"""Validation metric helpers for segmentation scoring."""

from dataclasses import dataclass, field


@dataclass(slots=True)
class ValidationMetrics:
    """v2 validation metrics: per-axis CORN loss/acc + per-axis mIoU."""

    rank_loss_total: float = 0.0
    rank_loss_by_axis: dict[str, float] = field(default_factory=dict)
    rank_acc_by_axis: dict[str, float] = field(default_factory=dict)
    miou_by_axis: dict[str, float | None] = field(default_factory=dict)
    mean_miou: float | None = None
    # Task A3 val diagnostics (read-only; ADD only, do not change selection).
    # Unweighted per-axis BCE: same rank loss with class_weights dropped, so
    # it is comparable across reweight settings. Confusion matrix, per-rank
    # IoU + support: surface the per-axis rank confusion (e.g. driv
    # current<->opposite). All attribute-agnostic, keyed by axis name.
    rank_loss_unweighted_total: float | None = None
    rank_loss_unweighted_by_axis: dict[str, float] = field(default_factory=dict)
    confusion_by_axis: dict[str, list[list[int]]] = field(default_factory=dict)
    per_rank_iou_by_axis: dict[str, list[float | None]] = field(default_factory=dict)
    support_by_axis: dict[str, list[int]] = field(default_factory=dict)

    def to_log_dict(self) -> dict[str, float]:
        """Format metrics for W&B logging. v2 only uses CORN, so the prefix is always 'corn'."""
        payload: dict[str, float] = {
            "val/corn_loss": float(self.rank_loss_total),
        }
        for name, v in self.rank_loss_by_axis.items():
            payload[f"val/corn_loss_{name}"] = float(v)
        for name, v in self.rank_acc_by_axis.items():
            payload[f"val/corn_acc_{name}"] = float(v)
        for name, v in self.miou_by_axis.items():
            if v is not None:
                payload[f"val/miou_{name}"] = float(v)
        if self.mean_miou is not None:
            payload["val/mean_miou"] = float(self.mean_miou)
        if self.rank_loss_unweighted_total is not None:
            payload["val/corn_loss_unw"] = float(self.rank_loss_unweighted_total)
        for axis, value in self.rank_loss_unweighted_by_axis.items():
            payload[f"val/corn_loss_unw_{axis}"] = float(value)
        for axis, matrix in self.confusion_by_axis.items():
            for i, row in enumerate(matrix):
                for j, count in enumerate(row):
                    payload[f"val/conf_{axis}_{i}_{j}"] = float(count)
        for axis, support_values in self.support_by_axis.items():
            iou_values = self.per_rank_iou_by_axis.get(axis, [])
            for k, support in enumerate(support_values):
                payload[f"val/support_{axis}_r{k}"] = float(support)
                iou = iou_values[k] if k < len(iou_values) else None
                if support > 0 and iou is not None:
                    payload[f"val/iou_{axis}_r{k}"] = float(iou)
        return payload
