"""Cheap scalar signals logged during decoder training.

The grad-norm monitor is constant-time on tensor shape and adds negligible
cost to the forward/backward path. It directly targets the failure modes
identified in the 2026-05-18 diagnostic round.
"""

from __future__ import annotations

import torch


def gradient_norms_per_group(
    named_params: list[tuple[str, torch.nn.Parameter]],
    prefix_groups: dict[str, list[str]],
) -> dict[str, float]:
    """Bucket parameter gradients into named groups by name prefix and
    return the L2 norm of each group as a Python float.

    Parameters whose name does not match any prefix are ignored. Parameters
    that have no gradient yet (``.grad is None``) contribute 0.
    """
    sums: dict[str, float] = {name: 0.0 for name in prefix_groups}
    for param_name, param in named_params:
        grad = param.grad
        if grad is None:
            continue
        for group_name, prefixes in prefix_groups.items():
            if any(param_name.startswith(prefix) for prefix in prefixes):
                sums[group_name] += float((grad.detach() ** 2).sum().item())
                break
    return {name: float(value ** 0.5) for name, value in sums.items()}
