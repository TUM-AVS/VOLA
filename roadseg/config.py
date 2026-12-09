"""Small dataclass-based configs shared by training and inference."""

from dataclasses import dataclass


DEFAULT_MODEL_NAME = "unsloth/Qwen3-VL-8B-Thinking"
DEFAULT_TRAIN_IMG_DIR = "carla/images/train"
DEFAULT_VAL_IMG_DIR = "carla/images/val"
DEFAULT_ATTRIBUTES_ROOT = "carla/attributes"
DEFAULT_SAVE_DIR = "output"
DEFAULT_WANDB_ENTITY = ""
DEFAULT_WANDB_PROJECT = "vola"


@dataclass(slots=True)
class TrainingState:
    """Resume state stored inside checkpoints."""

    epoch: int = 0
    completed_epochs: int = 0
    global_step: int = 0
    best_val_miou: float | None = None

    def to_dict(self) -> dict:
        """Serialize to a checkpoint-friendly plain dict."""
        return {
            "epoch": self.epoch,
            "completed_epochs": self.completed_epochs,
            "global_step": self.global_step,
            "best_val_miou": self.best_val_miou,
        }

    @classmethod
    def from_dict(cls, payload: dict | None) -> "TrainingState":
        """Build state from checkpoint payload, tolerating missing legacy keys."""
        data = payload or {}
        return cls(
            epoch=int(data.get("epoch") or 0),
            completed_epochs=int(data.get("completed_epochs") or data.get("epoch") or 0),
            global_step=int(data.get("global_step") or 0),
            best_val_miou=data.get("best_val_miou"),
        )


@dataclass(slots=True)
class TrainingConfig:
    """User-facing knobs for the training entrypoint."""

    model_name: str = DEFAULT_MODEL_NAME
    epochs: int = 10
    batch_size: int = 1
    num_workers: int = 4
    lr: float = 2e-4
    decoder_lr: float | None = None
    log_every: int = 10
    qualitative_every: int = 5
    run_mode: str = "train"
    overfit_size: int | None = None
    # First-N-samples subset training without the 50× repetition used by
    # ``--overfit``. Set via ``--subset-size N`` (mutually exclusive with
    # the overfit / one_iter / one_sample debug modes).
    subset_size: int | None = None
    save_dir: str = DEFAULT_SAVE_DIR
    wandb_entity: str = DEFAULT_WANDB_ENTITY
    wandb_project: str = DEFAULT_WANDB_PROJECT
    use_wandb: bool = False
    wandb_auto_commit: bool = True
    train_img_dir: str = DEFAULT_TRAIN_IMG_DIR
    val_img_dir: str = DEFAULT_VAL_IMG_DIR
    attributes_root: str = DEFAULT_ATTRIBUTES_ROOT
    lr_schedule: str = "cosine"
    lr_eta_min_factor: float = 0.01
    grad_clip_norm: float = 10.0
    warmup_fraction: float = 0.1
    resume_from: str | None = None
    freeze_vision_encoder: bool = False
    finetune_vision_layers: bool = False
    freeze_vlm: bool = False
    hflip: bool = True
    # Train with an empty system+user prompt (image-only) to ablate the prompt.
    ablate_prompt: bool = False
    # Ablate PointRend: drop the sparse point loss and replace the inference
    # subdivision with a plain bilinear upsample of the coarse logits. Isolates
    # the net effect of the whole PointRend mechanism (the rest of the decoder,
    # incl. the fine encoder, is unchanged).
    ablate_pointrend: bool = False
    # Optional per-epoch OOD/test tracking (log-only; best-checkpoint
    # selection stays on val mean_miou).
    test_img_dir: str | None = None
    anomaly_root: str | None = None
    anomaly_limit: int = 0
    ood_eval_every: int = 1
    weight_decay: float = 0.01
    decoder_dropout: float = 0.1
    ema_decay: float | None = None
    # Cap on the area (W*H) of the resized image fed to the vision encoder.
    # ``None`` keeps Qwen-VL's uncapped default; setting e.g. 960*540 cuts
    # LM image tokens ~4× and self-attention activations ~16×.
    max_image_pixels: int | None = None
    # CORN reweighting (spec § Loss-site changes).
    corn_class_reweight: bool = True
    corn_reweight_alpha: float = 0.5
    corn_reweight_cap: float = 10.0
    # CORN loss modulation. Reweighting (corn_class_reweight) is always
    # applied independently of this variant.
    corn_loss_variant: str = "focal"      # "focal" | "margin"
    focal_gamma: float = 0.0              # used when variant == "focal"; 0 ⇒ no modulation (plain reweighted BCE)
    # Nominal-head focal positive/negative balance (spec 2026-06-12). Only
    # consumed by head_type="nominal"; ignored otherwise.
    focal_alpha: float = 0.5
    # Global RNG seed (spec 2026-06-12). None = nondeterministic (unchanged).
    seed: int | None = None
    corn_margin: float = 3.0              # used when variant == "margin"
    # Warmup start factor (spec § Grad clip and warmup start factor).
    warmup_start_factor: float = 0.05
    llm_lora_weight_decay: float = 0.1
    # Qualitative panel sources (spec § Qualitative panel).
    ood_image_dir: str = "data/dataset_ObstacleTrack/images/"
    decoder_channels: int = 128
    # v2 RGB-skip decoder knobs (spec 2026-05-28).
    input_mlp_mid_dim: int = 256
    rgb_skip_channels: int = 64
    decoder_upsample: int = 8   # 8 ⇒ 3 dense + 2 PointRend; 4 ⇒ 2 dense + 3 PointRend

    # Ordinal head mechanism (CORAL spec §4): "corn" (default, chained
    # conditional) | "coral_strict" (shared score + bias ladder) |
    # "coral_relaxed" (independent thresholds + mono penalty).
    head_type: str = "corn"
    coral_mono_weight: float = 0.1

    # PointRend refiner (spec 2026-05-22 § 3.5).
    points_per_step: int = 2048
    subdivision_steps: int | None = None
    coarse_pred_each_layer: bool = True
    oversample_k: int = 3
    importance_beta: float = 0.75
    fine_encoder_channels: int = 128
    # Fine-feature/skip encoder backbone: "cnn" (RGBFineEncoder, default) or
    # "mobilevit" (frozen MobileViT-XXS pyramid + thin adapters).
    fine_encoder: str = "cnn"
    point_head_fc_dim: int = 256
    point_head_num_fc: int = 3
    # Scale-jitter aug. Upper bound of the per-sample scale (lower fixed at 0.5);
    # 1.0 = downscale-only (no crop ever triggers). After scaling, the frame is
    # cropped back to native ONLY if its area exceeds max_image_pixels; otherwise
    # it is fed whole. So with max_image_pixels at the native cap, 2.0 gives the
    # zoom-in resized-crop (the pre-2026-06-12 aug); with max_image_pixels raised
    # to >= the upscaled area (e.g. 4x native), 2.0 upscales without any crop.
    scale_jitter_max: float = 1.0
    # Gradient accumulation: optimizer steps once per this many micro-batches.
    # 1 = step every batch (unchanged). batch_size=1 + grad_accum=N keeps the
    # effective batch and the optimizer-step count of a batch=N run.
    grad_accum: int = 1
    # Pixel-weighted gradient accumulation for the COARSE rank loss. When True
    # and grad_accum>1, each micro-batch's coarse loss is pooled by valid-pixel
    # count across the accumulation window, so an image with more valid coarse
    # pixels pulls harder (matching a pixel-pooled batch). The point loss is
    # left on the per-micro 1/grad_accum average. No-op at grad_accum=1. Not
    # supported for the nominal head.
    coarse_pixel_weighted_accum: bool = False
    # Finetune the MobileViT fine-encoder backbone (BN-frozen). cnn has no
    # frozen backbone, so this is mobilevit-only.
    finetune_fine_encoder: bool = False
    # MobileViT-finetune LR as a fraction of the decoder LR (0.1 -> 10x smaller).
    fine_encoder_lr_scale: float = 0.1

    # Frozen-LLM ablation arm (spec 2026-05-22 § 7).
    freeze_llm: bool = False
    # Drop LLM decoder layers strictly above the mid-layer hidden-state tap.
    # Those layers cannot influence the loss (they sit downstream of the
    # captured tensor) and their LoRA adapters never see gradient — removing
    # them is a free ~38% LLM forward+backward speedup with bit-identical
    # captured-tensor outputs.
    truncate_llm_after_tap: bool = False
    # Fraction of LLM depth at which to tap the hidden state. Drives both
    # the forward hook in ``forward_vlm_with_features_and_logits`` and the
    # cut point in ``truncate_llm_at_tap``. Default 0.6 matches the
    # historical hardcoded value.
    llm_tap_ratio: float = 0.6

    @property
    def effective_decoder_lr(self) -> float:
        """Decoder LR with fallback multiplier when no explicit value is set."""
        if self.decoder_lr is not None:
            return self.decoder_lr
        return self.lr * 3.0

    def validate(self) -> None:
        """Fail fast on invalid CLI combinations before training starts."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.scale_jitter_max <= 0:
            raise ValueError(f"scale_jitter_max must be > 0, got {self.scale_jitter_max}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.coarse_pixel_weighted_accum and self.head_type == "nominal":
            raise ValueError(
                "coarse_pixel_weighted_accum is not supported for head_type='nominal'"
            )
        if self.fine_encoder_lr_scale <= 0:
            raise ValueError(f"fine_encoder_lr_scale must be > 0, got {self.fine_encoder_lr_scale}")
        if self.finetune_fine_encoder and self.fine_encoder != "mobilevit":
            raise ValueError(
                "finetune_fine_encoder requires fine_encoder='mobilevit', "
                f"got {self.fine_encoder!r}"
            )
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.run_mode not in {"train", "one_sample", "one_iter", "overfit", "subset"}:
            raise ValueError(f"Unknown run mode: {self.run_mode}")
        if self.run_mode == "overfit" and (self.overfit_size is None or self.overfit_size <= 0):
            raise ValueError("overfit_size must be > 0 when run_mode='overfit'")
        if self.run_mode == "subset" and (self.subset_size is None or self.subset_size <= 0):
            raise ValueError("subset_size must be > 0 when run_mode='subset'")
        if self.subset_size is not None and self.run_mode == "overfit":
            raise ValueError(
                "subset_size and overfit_size are mutually exclusive; pick one debug mode"
            )
        if self.lr_schedule not in {"cosine", "constant"}:
            raise ValueError(f"Unknown lr_schedule: {self.lr_schedule}")
        if not (0.0 < self.lr_eta_min_factor < 1.0):
            raise ValueError(
                f"lr_eta_min_factor must be in (0.0, 1.0), got {self.lr_eta_min_factor}"
            )
        if self.grad_clip_norm <= 0:
            raise ValueError("grad_clip_norm must be > 0")
        if not (0.0 <= self.warmup_fraction < 1.0):
            raise ValueError("warmup_fraction must be in [0.0, 1.0)")
        if self.qualitative_every <= 0:
            raise ValueError("qualitative_every must be > 0")
        if self.decoder_lr is not None and self.decoder_lr <= 0:
            raise ValueError("decoder_lr must be > 0")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if not (0.0 <= self.decoder_dropout < 1.0):
            raise ValueError(f"decoder_dropout must be in [0.0, 1.0), got {self.decoder_dropout}")
        if self.ema_decay is not None and not (0.0 < self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0.0, 1.0), got {self.ema_decay}")
        if not 0.0 <= self.llm_tap_ratio <= 1.0:
            raise ValueError(f"llm_tap_ratio must be in [0, 1], got {self.llm_tap_ratio}")
        if self.max_image_pixels is not None and self.max_image_pixels <= 0:
            raise ValueError(
                f"max_image_pixels must be > 0 when set, got {self.max_image_pixels}"
            )
        if self.corn_reweight_alpha < 0:
            raise ValueError(
                f"corn_reweight_alpha must be >= 0, got {self.corn_reweight_alpha}"
            )
        if self.corn_reweight_cap <= 0:
            raise ValueError(
                f"corn_reweight_cap must be > 0, got {self.corn_reweight_cap}"
            )
        if self.corn_loss_variant not in {"focal", "margin"}:
            raise ValueError(
                f"corn_loss_variant must be 'focal' or 'margin', "
                f"got {self.corn_loss_variant!r}"
            )
        if self.focal_gamma < 0:
            raise ValueError(f"focal_gamma must be >= 0, got {self.focal_gamma}")
        if not 0.0 <= self.focal_alpha <= 1.0:
            raise ValueError(f"focal_alpha must be in [0, 1], got {self.focal_alpha}")
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"seed must be >= 0 or None, got {self.seed}")
        if self.corn_margin < 0:
            raise ValueError(f"corn_margin must be >= 0, got {self.corn_margin}")
        if self.llm_lora_weight_decay < 0:
            raise ValueError(
                f"llm_lora_weight_decay must be >= 0, got {self.llm_lora_weight_decay}"
            )
        if self.head_type not in {"corn", "coral_strict", "coral_relaxed", "nominal"}:
            raise ValueError(
                f"head_type must be 'corn', 'coral_strict', 'coral_relaxed' or "
                f"'nominal', got {self.head_type!r}"
            )
        if self.coral_mono_weight < 0:
            raise ValueError(
                f"coral_mono_weight must be >= 0, got {self.coral_mono_weight}"
            )
        if self.decoder_channels <= 0:
            raise ValueError(
                f"decoder_channels must be > 0, got {self.decoder_channels}"
            )
        if self.decoder_upsample < 2 or (self.decoder_upsample & (self.decoder_upsample - 1)) != 0:
            raise ValueError(f"decoder_upsample must be a power of 2 >= 2, got {self.decoder_upsample}")
        if self.decoder_upsample > 32:
            raise ValueError(f"decoder_upsample must be <= patch_size*spatial_merge (32), got {self.decoder_upsample}")
        if self.input_mlp_mid_dim <= 0:
            raise ValueError(f"input_mlp_mid_dim must be > 0, got {self.input_mlp_mid_dim}")
        if self.rgb_skip_channels <= 0:
            raise ValueError(f"rgb_skip_channels must be > 0, got {self.rgb_skip_channels}")
        if self.points_per_step <= 0:
            raise ValueError(f"points_per_step must be > 0, got {self.points_per_step}")
        if self.subdivision_steps is not None and self.subdivision_steps <= 0:
            raise ValueError(
                f"subdivision_steps must be > 0 or None (auto-derive), "
                f"got {self.subdivision_steps}"
            )
        if self.oversample_k < 1:
            raise ValueError(f"oversample_k must be >= 1, got {self.oversample_k}")
        if not 0.0 <= self.importance_beta <= 1.0:
            raise ValueError(
                f"importance_beta must be in [0, 1], got {self.importance_beta}"
            )
        if self.fine_encoder_channels <= 0:
            raise ValueError(
                f"fine_encoder_channels must be > 0, got {self.fine_encoder_channels}"
            )
        if self.fine_encoder not in {"cnn", "mobilevit"}:
            raise ValueError(
                f"fine_encoder must be 'cnn' or 'mobilevit', got {self.fine_encoder!r}"
            )
        if self.point_head_fc_dim <= 0:
            raise ValueError(f"point_head_fc_dim must be > 0, got {self.point_head_fc_dim}")
        if self.point_head_num_fc < 1:
            raise ValueError(f"point_head_num_fc must be >= 1, got {self.point_head_num_fc}")
        if self.anomaly_limit < 0:
            raise ValueError(f"anomaly_limit must be >= 0, got {self.anomaly_limit}")
        if self.ood_eval_every < 1:
            raise ValueError(f"ood_eval_every must be >= 1, got {self.ood_eval_every}")


@dataclass(slots=True)
class InferenceConfig:
    """Runtime options for a single-image inference pass."""

    image_path: str
    checkpoint_path: str = f"{DEFAULT_SAVE_DIR}/last_checkpoint.pt"
    output_dir: str = "outputs"
