"""Frozen MobileViT-XXS pyramid + thin trainable adapters for the u8 fine encoder.

MobileViTGuidance is ported from the abandoned branch (guided_upsample.py);
a later task adds MobileViTFineEncoder, which adapts its pyramid to the u8
decoder's dense skip + PointRend fine-feature consumers. timm mobilevit_xxs
feature_info: reductions (2,4,8,16,32) at channels (16,24,48,64,320). Input is
raw [0,1] floats (cvnets weights take unnormalized input).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MobileViTGuidance(nn.Module):
    """MobileViT-XXS feature pyramid for guided upsampling (frozen by default).

    Returns one guidance map per pyramid level, coarsest first. A decoder with
    n vote-transport stages consumes n+1 levels: the coarsest (/32 = the token
    grid) is the keys for stage 0, and each finer level the queries for its
    stage. For n = 4 that is reductions /32, /16, /8, /4, /2 (num_levels = 5).
    Input images are (B, 3, H, W) float in [0, 1] (the decoder's ``image``
    tensor); they are resized to ``(gh*32, gw*32)`` — the geometry the Qwen
    processor used — and fed to the encoder as raw [0, 1] floats: timm's
    cvnets MobileViT weights take unnormalized input (resolved data config
    mean (0,0,0), std (1,1,1)).

    ``set_trainable(True)`` switches to BN-frozen finetuning: conv/affine
    weights receive gradients, but the module stays pinned to eval so the
    ImageNet BN running stats never adapt to batch (=4) statistics.
    """

    # timm mobilevit_xxs feature_info: reductions (2, 4, 8, 16, 32) at
    # channels (16, 24, 48, 64, 320). Validated 2026-06-09 (spec § 4.3).
    _COARSE_FIRST_INDICES = (4, 3, 2, 1, 0)  # reductions 32, 16, 8, 4, 2

    def __init__(self, num_levels: int, pretrained: bool = True):
        super().__init__()
        if not (1 <= num_levels <= 5):
            raise ValueError(f"num_levels must be in [1, 5], got {num_levels}")
        import timm

        indices = sorted(self._COARSE_FIRST_INDICES[:num_levels])
        self.encoder = timm.create_model(
            "mobilevit_xxs",
            pretrained=pretrained,
            features_only=True,
            out_indices=indices,
        )
        # timm returns features fine->coarse; the decoder consumes coarse->fine.
        self.guide_channels = list(reversed(self.encoder.feature_info.channels()))
        self.trainable = False
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def set_trainable(self, trainable: bool) -> "MobileViTGuidance":
        """Toggle BN-frozen finetuning: gradients on/off, eval pin unchanged."""
        self.trainable = bool(trainable)
        for p in self.encoder.parameters():
            p.requires_grad_(self.trainable)
        return self

    def train(self, mode: bool = True):
        # Permanently eval: the ImageNet BN running stats must not switch to
        # batch stats when the host decoder flips to train() — even when the
        # weights are being finetuned (BN-frozen finetuning).
        super().train(False)
        return self

    def forward(self, image: torch.Tensor, gh: int, gw: int) -> list[torch.Tensor]:
        img = F.interpolate(
            image.float(), size=(gh * 32, gw * 32),
            mode="bilinear", align_corners=False,
        )
        if self.trainable:
            feats = self.encoder(img)
            return list(reversed(feats))  # coarsest first
        with torch.no_grad():
            feats = self.encoder(img)
        return [f.detach() for f in reversed(feats)]  # coarsest first


class MobileViTFineEncoder(nn.Module):
    """Frozen MobileViT-XXS pyramid -> thin 1x1 adapters for the u8 decoder.

    Level->consumer mapping (image grid is /32; the pyramid reductions land on
    the u8 stage grids exactly):
      up-stage 1 (image/16) <- reduction-16 (64ch)
      up-stage 2 (image/8)  <- reduction-8  (48ch)
      up-stage 3 (image/4)  <- reduction-4  (24ch)
      PointRend  (image/2)  <- reduction-2  (16ch)
    Each adapter is a 1x1 conv: stage skips -> rgb_skip_channels; PointRend
    fine -> fine_encoder_channels. The backbone never trains; adapters do.
    """
    # MobileViTGuidance returns coarse->fine: [/32, /16, /8, /4, /2].
    _STAGE_PYRAMID_IDX = (1, 2, 3)   # reductions 16, 8, 4 for stages 1,2,3
    _POINTREND_PYRAMID_IDX = 4       # reduction 2

    def __init__(self, num_stages: int, rgb_skip_channels: int,
                 fine_encoder_channels: int, pretrained: bool = True):
        super().__init__()
        if num_stages != 3:
            raise ValueError(
                f"MobileViTFineEncoder maps the u8 3-stage decoder (decoder_upsample=8); "
                f"got num_stages={num_stages}. Generalizing the level map is out of scope.")
        self.guidance = MobileViTGuidance(num_levels=5, pretrained=pretrained)
        ch = self.guidance.guide_channels  # coarse->fine: [320, 64, 48, 24, 16]
        self.stage_adapters = nn.ModuleList([
            nn.Conv2d(ch[i], rgb_skip_channels, kernel_size=1) for i in self._STAGE_PYRAMID_IDX
        ])
        self.pointrend_adapter = nn.Conv2d(ch[self._POINTREND_PYRAMID_IDX],
                                           fine_encoder_channels, kernel_size=1)

    def forward(self, image: torch.Tensor, gh: int, gw: int):
        pyramid = self.guidance(image, gh, gw)  # coarse->fine, list of 5
        stage_skips = [adapter(pyramid[idx])
                       for adapter, idx in zip(self.stage_adapters, self._STAGE_PYRAMID_IDX)]
        pointrend_fine = self.pointrend_adapter(pyramid[self._POINTREND_PYRAMID_IDX])
        return stage_skips, pointrend_fine
