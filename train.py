"""Thin CLI wrapper around the training service."""

import argparse

from roadseg.config import (
    DEFAULT_WANDB_ENTITY as WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT as WANDB_PROJECT,
    TrainingConfig,
)

CLI_DEFAULT_MODEL_NAME = "Qwen/Qwen3.5-4B"
CLI_DEFAULT_SAVE_DIR = "output"
CLI_DEFAULT_TRAIN_IMG_DIR = "carla/images/train"
CLI_DEFAULT_VAL_IMG_DIR = "carla/images/val"
CLI_DEFAULT_ATTRIBUTES_ROOT = "carla/attributes"


def run_training(**kwargs) -> None:
    """Build a training config and delegate execution to the trainer."""
    from roadseg.training import RoadSegTrainer

    RoadSegTrainer(TrainingConfig(**kwargs)).run()


def _parse_args(argv=None) -> argparse.Namespace:
    """Expose the supported training and debug modes on the command line."""
    parser = argparse.ArgumentParser(description="Qwen3-VL road segmentation finetuning")
    parser.add_argument(
        "--model-name",
        type=str,
        default=CLI_DEFAULT_MODEL_NAME,
        help="Vision-language model identifier passed to Unsloth FastVisionModel.from_pretrained",
    )
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument(
        "--decoder-lr",
        type=float,
        default=5e-4,
        help="Optional decoder-specific learning rate; defaults to 3x the base learning rate",
    )
    parser.add_argument("--log-every", type=int, default=10, help="Print losses every N iterations")
    parser.add_argument(
        "--qualitative-every",
        type=int,
        default=20,
        help="Run qualitative validation logging every N epochs",
    )
    parser.add_argument("--save-dir", type=str, default=CLI_DEFAULT_SAVE_DIR, help="Directory to save last checkpoint")
    parser.add_argument("--wandb-entity", type=str, default=WANDB_ENTITY, help="Weights & Biases entity")
    parser.add_argument("--wandb-project", type=str, default=WANDB_PROJECT, help="Weights & Biases project")
    parser.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Log to Weights & Biases (default: off).",
    )
    parser.add_argument(
        "--wandb-auto-commit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Git-snapshot changed .py before training (use --no-wandb-auto-commit to disable).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--one_sample",
        action="store_true",
        help="Run a single-sample forward/loss smoke pass and stop",
    )
    mode_group.add_argument(
        "--one_iter",
        action="store_true",
        help="Run exactly one full epoch over the whole training set",
    )
    mode_group.add_argument(
        "--overfit",
        type=int,
        metavar="N",
        help="Train on the first N samples only, repeated internally 50x per epoch",
    )
    mode_group.add_argument(
        "--subset-size",
        type=int,
        default=None,
        metavar="N",
        help="Train on the first N samples only, with NO repetition (one pass per epoch). "
        "Use --overfit for the 50x-repeated variant.",
    )
    parser.add_argument("--train-img-dir", type=str, default=CLI_DEFAULT_TRAIN_IMG_DIR, help="Training image directory")
    parser.add_argument("--val-img-dir", type=str, default=CLI_DEFAULT_VAL_IMG_DIR, help="Validation image directory")
    parser.add_argument(
        "--attributes-root",
        type=str,
        default=CLI_DEFAULT_ATTRIBUTES_ROOT,
        help="Root holding one subfolder per attribute, each with train/val/test rank masks",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "constant"],
        help="LR schedule: 'cosine' (warmup + cosine decay) or 'constant' (fixed LR throughout)",
    )
    parser.add_argument(
        "--lr-eta-min-factor",
        type=float,
        default=0.1,
        help="Cosine eta_min as a fraction of each param-group's own base lr (per-group floor)",
    )
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=10.0,  # was 1.0; see docs/development.md 2026-05-20 (LR)
        help="Maximum gradient L2 norm for gradient clipping",
    )
    parser.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.03,
        help="Fraction of total optimizer steps used for linear LR warmup",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to a saved checkpoint to continue training from",
    )
    parser.add_argument(
        "--freeze-vision-encoder",
        action="store_true",
        default=False,
        help="Freeze all LoRA parameters in the visual backbone. "
        "Only the decoder, LLM LoRA, and embeddings remain trainable.",
    )
    parser.add_argument(
        "--freeze-vlm",
        action="store_true",
        default=False,
        help="Diagnostic: freeze the entire VLM (vision + language LoRA + "
        "new-token embeddings). Only the decoder trains. Tests whether the "
        "LM contributes useful signal at all.",
    )
    parser.add_argument(
        "--finetune-vision-layers",
        action="store_true",
        default=False,
        help="Train LoRA on the Qwen vision tower too (default: vision LoRA disabled).",
    )
    parser.add_argument(
        "--ablate-prompt",
        action="store_true",
        default=False,
        help="Train with an empty system+user prompt (image only) to ablate the prompt.",
    )
    parser.add_argument(
        "--ablate-pointrend",
        action="store_true",
        default=False,
        help="Ablate PointRend: drop the point loss and bilinear-upsample the "
             "coarse logits instead of running subdivision (refiner left unused).",
    )
    parser.add_argument("--hflip", dest="hflip", action="store_true", default=True,
                        help="Horizontal flip augmentation (default on).")
    parser.add_argument("--no-hflip", dest="hflip", action="store_false",
                        help="Disable horizontal flip (flip-off A/B arm).")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="AdamW decoupled weight decay for 2D+ weight matrices. "
        "Biases and norm params are exempted automatically. Default: 0.01.",
    )
    parser.add_argument(
        "--decoder-dropout",
        type=float,
        default=0.1,
        help="Dropout rate applied inside decoder ResBlocks, MLP heads, and attention layers. Default: 0.1.",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="If set, maintain an EMA of trainable params with this decay (e.g. 0.9999). "
        "Validation and best_checkpoint use the EMA weights.",
    )
    parser.add_argument(
        "--max-image-pixels",
        type=int,
        default=921600,
        help="Cap on the area (W*H) of the resized image fed to Qwen's vision "
             "encoder. Qwen-VL ships uncapped (~16M px²); 1280×720 CARLA frames "
             "produce ~880 LM tokens after merge. Set e.g. 518400 (960*540) to "
             "cut LM image tokens ~4× and self-attention activations ~16×. "
             "None keeps the default cap.",
    )
    parser.add_argument(
        "--scale-jitter-max", type=float, default=2.0,
        help="Upper bound of train scale jitter (lower fixed at 0.5). 1.0 = "
             "downscale-only (default). 2.0 = also upscale-without-crop "
             "(needs a raised --max-image-pixels).",
    )
    parser.add_argument(
        "--grad-accum", type=int, default=1,
        help="Gradient accumulation: optimizer steps once per N micro-batches. "
             "batch_size=1 + grad_accum=N == effective batch N.",
    )
    parser.add_argument(
        "--coarse-pixel-weighted-accum", action="store_true", default=False,
        help="Pool the coarse rank loss by valid-pixel count across the "
             "grad-accum window so larger-content frames pull harder. "
             "No-op at grad_accum=1. Not for the nominal head.",
    )
    parser.add_argument(
        "--finetune-fine-encoder", action="store_true", default=False,
        help="Finetune the MobileViT fine-encoder backbone (BN-frozen) at "
             "--fine-encoder-lr-scale x decoder LR. mobilevit-only.",
    )
    parser.add_argument(
        "--fine-encoder-lr-scale", type=float, default=0.1,
        help="MobileViT-finetune LR as a fraction of the decoder LR.",
    )
    parser.add_argument(
        "--corn-class-reweight",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Per-axis-rank class reweighting on the CORN loss. "
             "Defaults on. Use --no-corn-class-reweight to disable.",
    )
    parser.add_argument(
        "--corn-reweight-alpha",
        type=float,
        default=0.5,
        help="Exponent for the per-axis-rank weight (w_r = (max_freq / freq_r)^alpha). "
             "0.5 = sqrt-inverse-frequency.",
    )
    parser.add_argument(
        "--corn-reweight-cap",
        type=float,
        default=10.0,
        help="Cap on the per-axis-rank weight to prevent extreme weights on ultra-rare classes.",
    )
    parser.add_argument(
        "--corn-loss-variant",
        type=str,
        default="focal",
        choices=["focal", "margin"],
        help="CORN per-pixel modulation. 'focal' uses (1 - p_t)^gamma * BCE; "
             "'margin' uses -log sigmoid(signed_logit - m). Reweighting "
             "(--corn-class-reweight) is always honored independently.",
    )
    parser.add_argument(
        "--head-type",
        type=str,
        default="nominal",
        choices=["corn", "coral_strict", "coral_relaxed", "nominal"],
        help="Head mechanism. corn = chained conditional gates (default); "
             "coral_strict = shared score + bias ladder; coral_relaxed = "
             "independent thresholds + mono penalty; nominal = non-ordinal "
             "K-way classifier (one-hot focal BCE, argmax decode).",
    )
    parser.add_argument(
        "--coral-mono-weight",
        type=float,
        default=0.1,
        help="lambda for the coral_relaxed monotonicity penalty "
             "lambda*mean(relu(z_{k+1}-z_k)). Ignored for other head types.",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focal-variant gamma. Default 0 = no modulation (plain reweighted BCE). "
             "Pass --focal-gamma 2.0 for RetinaNet-style focal.",
    )
    parser.add_argument(
        "--focal-alpha",
        type=float,
        default=0.25,
        help="Focal positive-class weight for head_type=nominal (alpha in "
             "[0,1]; 0.5 = neutral). Ignored for other head types.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global RNG seed (python/numpy/torch/cuda) + dataloader shuffle. "
             "Default None = nondeterministic (unchanged behavior).",
    )
    parser.add_argument(
        "--corn-margin",
        type=float,
        default=3.0,
        help="Margin-variant logit shift. 0 reduces to plain signed BCE; "
             "sigma(3) ≈ 0.95 confidence target before gradient flattens.",
    )
    parser.add_argument(
        "--warmup-start-factor",
        type=float,
        default=0.05,
        help="LinearLR warmup start factor. Default 0.05 (5%% of peak LR at iter 1).",
    )
    parser.add_argument(
        "--llm-lora-weight-decay",
        type=float,
        default=0.1,
        help="Weight decay applied to LoRA params whose name does NOT contain 'visual'. "
             "Bounds the LoRA-induced inflation of LLM hidden states. Default 0.1.",
    )
    parser.add_argument(
        "--decoder-channels",
        type=int,
        default=256,
        help="Spatial-decoder channel width C "
             "(spec 2026-05-21 § 9). Default 128.",
    )
    parser.add_argument(
        "--input-mlp-mid-dim",
        type=int,
        default=256,
        help="Bottleneck width of the v2 decoder input MLP (spec 2026-05-28). "
             "Default 256.",
    )
    parser.add_argument(
        "--rgb-skip-channels",
        type=int,
        default=64,
        help="Channel width of the v2 RGB-skip connection (spec 2026-05-28). "
             "Default 64.",
    )
    parser.add_argument(
        "--decoder-upsample",
        type=int,
        default=8,
        help="Dense upsample factor of the v2 decoder (spec 2026-05-28). "
             "8 ⇒ 3 dense + 2 PointRend (default); 4 ⇒ 2 dense + 3 PointRend. "
             "Must be a power of 2 in [2, 32].",
    )
    parser.add_argument(
        "--ood-image-dir",
        type=str,
        default="data/dataset_ObstacleTrack/images/",
        help="Image-only directory used for OOD qualitative samples.",
    )
    parser.add_argument(
        "--test-img-dir",
        type=str,
        default="carla/images/test",
        help="Optional CARLA test-split images; per-epoch metrics logged under test/*.",
    )
    parser.add_argument(
        "--anomaly-root",
        type=str,
        default=None,
        help="AnomalyTrack root (_annotations.coco.json + images/); per-epoch "
             "per-rank STRICT metrics logged under anomaly/*. Log-only: "
             "best-checkpoint selection stays on val mean_miou.",
    )
    parser.add_argument(
        "--anomaly-limit",
        type=int,
        default=0,
        help="First N annotated anomaly images per eval (0 = all; smoke uses a small N).",
    )
    parser.add_argument(
        "--ood-eval-every",
        type=int,
        default=1,
        help="Run the test/anomaly tracking every N epochs.",
    )
    # PointRend refiner knobs (spec 2026-05-22 § 3.5).
    parser.add_argument(
        "--points-per-step",
        type=int,
        default=4096,
        help="N uncertain points the PointRend MLP refines per subdivision step.",
    )
    parser.add_argument(
        "--subdivision-steps",
        type=int,
        default=None,
        help="PointRend refiner subdivision steps. When omitted, auto-derived "
             "from patch_size × spatial_merge_size / decoder_upsample (= 2 for "
             "Qwen3.5-VL with the default --decoder-upsample 8).",
    )
    parser.add_argument(
        "--coarse-pred-each-layer",
        action="store_true",
        help="Re-inject coarse logit at every PointHead MLP layer (paper default ON).",
    )
    parser.add_argument(
        "--no-coarse-pred-each-layer",
        dest="coarse_pred_each_layer",
        action="store_false",
    )
    parser.add_argument(
        "--oversample-k",
        type=int,
        default=None,
        help="Training-time biased-sampling over-generation factor (paper k=3).",
    )
    parser.add_argument(
        "--importance-beta",
        type=float,
        default=None,
        help="Training-time biased-sampling importance fraction (paper β=0.75).",
    )
    parser.add_argument(
        "--fine-encoder-channels",
        type=int,
        default=None,
        help="Output channel count of RGBFineEncoder.",
    )
    parser.add_argument(
        "--fine-encoder",
        choices=("cnn", "mobilevit"),
        default="mobilevit",
        help="Fine-feature/skip encoder backbone: 'cnn' (RGBFineEncoder, "
             "default) or 'mobilevit' (frozen MobileViT-XXS pyramid).",
    )
    parser.add_argument("--point-head-fc-dim", type=int, default=None)
    parser.add_argument("--point-head-num-fc", type=int, default=None)
    parser.add_argument(
        "--freeze-llm",
        action="store_true",
        help="Freeze all LLM parameters.",
    )
    parser.add_argument(
        "--truncate-llm-after-tap",
        action="store_true",
        help="Drop LLM decoder layers strictly above the mid-layer hidden-state "
             "tap (round(llm_tap_ratio*N) for the loaded model). Those layers "
             "sit downstream of the captured tensor and contribute zero "
             "gradient — removing them is a free ~38%% LLM forward+backward "
             "speedup with bit-identical captured-tensor outputs.",
    )
    parser.add_argument(
        "--llm-tap-ratio",
        type=float,
        default=0.6,
        help="Fraction of LLM depth at which to tap the hidden state. Drives "
             "both the forward hook and the cut point used by "
             "--truncate-llm-after-tap. Default 0.6.",
    )
    parser.set_defaults(coarse_pred_each_layer=None)
    return parser.parse_args(argv)


def parse_args() -> argparse.Namespace:
    """Backward-compatible wrapper that parses from sys.argv."""
    return _parse_args()


def main() -> None:
    """Translate CLI flags into a TrainingConfig-friendly shape."""
    args = _parse_args()
    run_mode = "train"
    overfit_size = None
    subset_size = None
    epochs = args.epochs
    if args.one_sample:
        run_mode = "one_sample"
    elif args.one_iter:
        run_mode = "one_iter"
        epochs = 1
    elif args.overfit is not None:
        run_mode = "overfit"
        overfit_size = args.overfit
    elif args.subset_size is not None:
        run_mode = "subset"
        subset_size = args.subset_size

    # PointRend refiner knobs: use the TrainingConfig default when the CLI
    # flag wasn't provided (None sentinel pattern). Booleans (freeze_llm,
    # coarse_pred_each_layer) are handled separately below.
    pointrend_kwargs: dict = {}
    for cli_name in (
        "points_per_step",
        "subdivision_steps",
        "oversample_k",
        "importance_beta",
        "fine_encoder_channels",
        "point_head_fc_dim",
        "point_head_num_fc",
    ):
        val = getattr(args, cli_name, None)
        if val is not None:
            pointrend_kwargs[cli_name] = val
    if args.coarse_pred_each_layer is not None:
        pointrend_kwargs["coarse_pred_each_layer"] = args.coarse_pred_each_layer

    run_training(
        model_name=args.model_name,
        epochs=epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        decoder_lr=args.decoder_lr,
        log_every=args.log_every,
        qualitative_every=args.qualitative_every,
        run_mode=run_mode,
        overfit_size=overfit_size,
        subset_size=subset_size,
        save_dir=args.save_dir,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        use_wandb=args.wandb,
        wandb_auto_commit=args.wandb_auto_commit,
        train_img_dir=args.train_img_dir,
        val_img_dir=args.val_img_dir,
        attributes_root=args.attributes_root,

        lr_schedule=args.lr_schedule,
        lr_eta_min_factor=args.lr_eta_min_factor,
        grad_clip_norm=args.grad_clip_norm,
        warmup_fraction=args.warmup_fraction,
        resume_from=args.resume_from,
        freeze_vision_encoder=args.freeze_vision_encoder,
        finetune_vision_layers=args.finetune_vision_layers,
        freeze_vlm=args.freeze_vlm,
        ablate_prompt=args.ablate_prompt,
        ablate_pointrend=args.ablate_pointrend,
        hflip=args.hflip,
        weight_decay=args.weight_decay,
        decoder_dropout=args.decoder_dropout,
        ema_decay=args.ema_decay,
        max_image_pixels=args.max_image_pixels,
        scale_jitter_max=args.scale_jitter_max,
        grad_accum=args.grad_accum,
        coarse_pixel_weighted_accum=args.coarse_pixel_weighted_accum,
        finetune_fine_encoder=args.finetune_fine_encoder,
        fine_encoder_lr_scale=args.fine_encoder_lr_scale,
        corn_class_reweight=args.corn_class_reweight,
        corn_reweight_alpha=args.corn_reweight_alpha,
        corn_reweight_cap=args.corn_reweight_cap,
        corn_loss_variant=args.corn_loss_variant,
        head_type=args.head_type,
        coral_mono_weight=args.coral_mono_weight,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        seed=args.seed,
        corn_margin=args.corn_margin,
        warmup_start_factor=args.warmup_start_factor,
        llm_lora_weight_decay=args.llm_lora_weight_decay,
        ood_image_dir=args.ood_image_dir,
        test_img_dir=args.test_img_dir,
        anomaly_root=args.anomaly_root,
        anomaly_limit=args.anomaly_limit,
        ood_eval_every=args.ood_eval_every,
        decoder_channels=args.decoder_channels,
        input_mlp_mid_dim=args.input_mlp_mid_dim,
        rgb_skip_channels=args.rgb_skip_channels,
        decoder_upsample=args.decoder_upsample,
        fine_encoder=args.fine_encoder,
        truncate_llm_after_tap=bool(args.truncate_llm_after_tap),
        llm_tap_ratio=args.llm_tap_ratio,
        freeze_llm=bool(args.freeze_llm),
        **pointrend_kwargs,
    )


if __name__ == "__main__":
    main()
