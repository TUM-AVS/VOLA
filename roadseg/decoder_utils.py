"""Decoder utilities used by the llm_as_repr decoder.

``icnr_`` is a private helper of ``PixelShuffleUp``;
``identify_image_token_positions`` maps LLM sequence positions to the
image-token grid.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def identify_image_token_positions(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor,
    image_token_id: int,
    spatial_merge_size: int,
) -> list[tuple[int, int]]:
    """Locate the contiguous image-token region in each sample.

    Returns a list of ``(start, end_exclusive)`` per batch sample. Uses the
    convention that the Qwen-VL chat template inserts a contiguous run of
    ``image_token_id`` whose length equals ``t * gh * gw // (merge ** 2)``.

    Args:
        input_ids: ``(B, S)`` long tensor (CPU is fine; we only iterate).
        image_grid_thw: ``(B, 3)`` long tensor giving per-image (t, gh, gw).
        image_token_id: the tokenizer's image placeholder id.
        spatial_merge_size: 1 or 2; Qwen's visual merge factor.

    Raises:
        RuntimeError: if a sample's expected run cannot be found.
    """
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be (B, S); got {tuple(input_ids.shape)}")
    if image_grid_thw.dim() != 2 or image_grid_thw.shape[1] != 3:
        raise ValueError(
            f"image_grid_thw must be (B, 3); got {tuple(image_grid_thw.shape)}"
        )
    merge_sq = max(1, spatial_merge_size) ** 2
    out: list[tuple[int, int]] = []
    for b in range(input_ids.shape[0]):
        ids = input_ids[b].tolist()
        t, gh, gw = (int(x) for x in image_grid_thw[b].tolist())
        n_tokens = (t * gh * gw) // merge_sq
        if n_tokens <= 0:
            raise RuntimeError(
                f"sample {b}: computed n_image_tokens={n_tokens} "
                f"from (t={t}, gh={gh}, gw={gw}, merge={spatial_merge_size})"
            )
        # Find the first contiguous run of image_token_id of length n_tokens.
        run_start = None
        i = 0
        while i <= len(ids) - n_tokens:
            if ids[i] == image_token_id and all(
                ids[i + j] == image_token_id for j in range(n_tokens)
            ):
                run_start = i
                break
            i += 1
        if run_start is None:
            raise RuntimeError(
                f"sample {b}: could not locate a contiguous run of "
                f"image_token_id={image_token_id} of length {n_tokens} in input_ids."
            )
        out.append((run_start, run_start + n_tokens))
    return out


def icnr_(weight: torch.Tensor, scale: int = 2) -> None:
    """ICNR sub-pixel-conv initializer (Aitken et al. 2017).

    Initializes ``weight`` (shape ``(C_out * scale**2, C_in, kH, kW)``)
    so that, after the following ``PixelShuffle(scale)``, the layer reproduces
    nearest-neighbor upsampling. Prevents checkerboard artifacts at init.
    """
    if weight.dim() != 4:
        raise ValueError(
            f"icnr_ expects a 4D conv weight; got shape {tuple(weight.shape)}"
        )
    out_ch_total, in_ch, kh, kw = weight.shape
    sub = out_ch_total // (scale ** 2)
    if sub * (scale ** 2) != out_ch_total:
        raise ValueError(
            f"icnr_ needs out_channels ({out_ch_total}) divisible by scale**2 "
            f"({scale ** 2})."
        )
    block = torch.empty(sub, in_ch, kh, kw)
    nn.init.kaiming_normal_(block)
    block = block.repeat_interleave(scale ** 2, dim=0)
    with torch.no_grad():
        weight.copy_(block)


class PixelShuffleUp(nn.Module):
    """Learnable ×2 upsampler: 3×3 conv → PixelShuffle(2). ICNR-initialized."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1)
        icnr_(self.conv.weight, scale=2)
        nn.init.zeros_(self.conv.bias)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shuffle(self.conv(x))
