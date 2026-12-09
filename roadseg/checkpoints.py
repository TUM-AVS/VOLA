"""Checkpoint helpers for saving/restoring the trainable state of the project."""

import json
import os
import shutil
from pathlib import Path

import torch

from roadseg.config import DEFAULT_MODEL_NAME, TrainingState
from roadseg.modeling import load_model_and_tokenizer, resolve_model_runtime_device

LLM_AS_REPR_ARCH_VERSION = "llm_as_repr_v2"     # LLMAsReprDecoder (Direction B, v2 RGB-skip)
VALID_ARCH_VERSIONS: set[str] = {
    LLM_AS_REPR_ARCH_VERSION,
}

# Disk pre-flight thresholds for save_last_checkpoint (spec § Change 3).
_LAST_CKPT_BOOTSTRAP_SIZE_MB = 500
_LAST_CKPT_DISK_HEADROOM_MULT = 2


def decoder_config_from_module(decoder) -> dict:
    """Persist the decoder shape so it can be reconstructed before loading weights."""
    arch = decoder.arch_version
    return {
        "arch_version": arch,
        "text_dim": int(decoder.text_dim),
        "decoder_channels": int(decoder.decoder_channels),
        "k_per_axis": [int(k) for k in decoder.k_per_axis],
        # Self-describing schema so a checkpoint reloads without the dataset:
        # attribute names, their question text, and colormap direction.
        "axis_names": [str(n) for n in decoder.axis_names],
        "questions": [str(q) for q in decoder.questions],
        "high_is_good": [bool(b) for b in decoder.high_is_good],
        "head_type": str(getattr(decoder, "head_type", "corn")),
        "input_mlp_mid_dim": int(decoder.input_mlp_mid_dim),
        "rgb_skip_channels": int(decoder.rgb_skip_channels),
        "decoder_upsample": int(decoder.decoder_upsample),
        # Refiner knobs that change inference behavior (points refined
        # per subdivision step / step count) or weight shapes.
        "points_per_step": int(decoder.refiner.points_per_step),
        "subdivision_steps": int(decoder.refiner.subdivision_steps),
        "fine_encoder_channels": int(decoder.refiner.fine_channels),
        # Fine-feature backbone (spec u8 C3). The cnn and mobilevit arms have
        # disjoint decoder parameters, so this guards against cross-loading
        # (see _build_decoder_from_config).
        "fine_encoder": str(getattr(decoder, "fine_encoder", "cnn")),
        # Inference behavior toggle: when True the reloaded decoder must also
        # bilinear-upsample coarse instead of running subdivision.
        "ablate_pointrend": bool(getattr(decoder, "ablate_pointrend", False)),
    }


def trainable_model_state_dict(model) -> dict[str, torch.Tensor]:
    """Store only trainable parameters to keep checkpoints smaller and PEFT-friendly."""
    state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            state[name] = param.detach().cpu()
    return state


def load_trainable_model_state_dict(model, state: dict[str, torch.Tensor]) -> None:
    """Copy a previously saved trainable-only state dict back into the model."""
    param_map = dict(model.named_parameters())
    missing = []
    for name, tensor in state.items():
        param = param_map.get(name)
        if param is None:
            missing.append(name)
            continue
        param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
    if missing:
        print(f"Warning: {len(missing)} trainable parameters in checkpoint not found in current model.")


def optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Move optimizer state tensors after resuming a CPU-loaded checkpoint."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device=device)


def save_checkpoint(
    model,
    tokenizer,
    decoder,
    save_dir: str,
    checkpoint_name: str,
    metadata_name: str,
    label: str,
    model_name: str = DEFAULT_MODEL_NAME,
    optimizer: torch.optim.Optimizer | None = None,
    training_state: TrainingState | None = None,
    extra_metadata: dict | None = None,
    arch_version: str = LLM_AS_REPR_ARCH_VERSION,
) -> Path:
    """Save a checkpoint plus a small JSON sidecar with human-readable metadata."""
    if arch_version not in VALID_ARCH_VERSIONS:
        raise ValueError(
            f"Unknown arch_version {arch_version!r}; expected one of {sorted(VALID_ARCH_VERSIONS)!r}."
        )

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    decoder_config = decoder_config_from_module(decoder)
    decoder_config["arch_version"] = arch_version

    checkpoint = {
        "model_name": model_name,
        "model_trainable_state": trainable_model_state_dict(model),
        "decoder_config": decoder_config,
        "decoder_state": {key: value.detach().cpu() for key, value in decoder.state_dict().items()},
    }
    # Persist the resolved LLM tap layer so inference taps the layer the
    # decoder was trained against, even for non-default --llm-tap-ratio runs.
    tap_idx = getattr(model, "_llm_tap_layer_idx", None)
    if tap_idx is not None:
        checkpoint["llm_tap_layer_idx"] = int(tap_idx)
    if optimizer is not None:
        checkpoint["optimizer_state"] = optimizer.state_dict()
    if training_state is not None:
        checkpoint["training_state"] = training_state.to_dict()

    checkpoint_file = save_path / checkpoint_name
    # Atomic write: stage to .tmp, then os.replace. Survives mid-write crashes.
    tmp_path = checkpoint_file.with_suffix(checkpoint_file.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, checkpoint_file)

    tokenizer_dir = save_path / "tokenizer"
    if not tokenizer_dir.exists():
        # The tokenizer never changes during training (no vocab additions).
        # Skip re-writing on subsequent saves.
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(tokenizer_dir))
        elif hasattr(tokenizer, "tokenizer") and hasattr(tokenizer.tokenizer, "save_pretrained"):
            tokenizer.tokenizer.save_pretrained(str(tokenizer_dir))

    metadata = {
        "model_name": model_name,
        "checkpoint_file": checkpoint_file.name,
    }
    if training_state is not None:
        metadata.update(training_state.to_dict())
    if extra_metadata is not None:
        metadata.update(extra_metadata)

    with (save_path / metadata_name).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Saved {label} checkpoint to: {checkpoint_file}")
    return checkpoint_file


def _resolve_decoder_arch_version(decoder) -> str:
    """Read ``decoder.arch_version`` and validate against known versions."""
    arch_version = getattr(decoder, "arch_version", None)
    if arch_version is None:
        raise ValueError(
            "Decoder is missing the ``arch_version`` property required to tag the checkpoint. "
            "Expected one of: " + ", ".join(sorted(VALID_ARCH_VERSIONS))
        )
    if arch_version not in VALID_ARCH_VERSIONS:
        raise ValueError(
            f"Decoder.arch_version {arch_version!r} is not one of "
            f"{sorted(VALID_ARCH_VERSIONS)!r}."
        )
    return arch_version


def save_last_checkpoint(
    model,
    tokenizer,
    decoder,
    save_dir: str,
    model_name: str = DEFAULT_MODEL_NAME,
    optimizer: torch.optim.Optimizer | None = None,
    training_state: TrainingState | None = None,
) -> Path | None:
    """Persist the latest training state, with disk pre-flight."""
    save_path = Path(save_dir)
    last_ckpt = save_path / "last_checkpoint.pt"
    if last_ckpt.exists():
        expected_bytes = last_ckpt.stat().st_size
    else:
        expected_bytes = _LAST_CKPT_BOOTSTRAP_SIZE_MB * 1024 * 1024
    threshold_bytes = _LAST_CKPT_DISK_HEADROOM_MULT * expected_bytes

    save_path.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(str(save_path)).free
    if free_bytes < threshold_bytes:
        free_mib = free_bytes // (1024 * 1024)
        threshold_mib = threshold_bytes // (1024 * 1024)
        epoch_str = ""
        if training_state is not None:
            epoch_str = f" at epoch={training_state.epoch}"
        print(
            f"WARN: skipping last_checkpoint save{epoch_str}, "
            f"free disk = {free_mib} MiB < threshold {threshold_mib} MiB"
        )
        return None

    return save_checkpoint(
        model=model,
        tokenizer=tokenizer,
        decoder=decoder,
        save_dir=save_dir,
        checkpoint_name="last_checkpoint.pt",
        metadata_name="checkpoint_meta.json",
        label="last",
        model_name=model_name,
        optimizer=optimizer,
        training_state=training_state,
        arch_version=_resolve_decoder_arch_version(decoder),
    )


def save_best_checkpoint(
    model,
    tokenizer,
    decoder,
    save_dir: str,
    metric_name: str,
    metric_value: float,
    epoch: int,
    model_name: str = DEFAULT_MODEL_NAME,
    optimizer: torch.optim.Optimizer | None = None,
    training_state: TrainingState | None = None,
) -> Path:
    """Persist the best validation checkpoint with the tracked metric in metadata."""
    return save_checkpoint(
        model=model,
        tokenizer=tokenizer,
        decoder=decoder,
        save_dir=save_dir,
        checkpoint_name="best_checkpoint.pt",
        metadata_name="best_checkpoint_meta.json",
        label="best",
        model_name=model_name,
        optimizer=optimizer,
        training_state=training_state,
        extra_metadata={"best_epoch": epoch, metric_name: metric_value},
        arch_version=_resolve_decoder_arch_version(decoder),
    )


def _validated_decoder_config(config: dict) -> dict:
    """Reject checkpoints whose arch_version is not one we know how to load."""
    arch_version = config.get("arch_version")
    if arch_version not in VALID_ARCH_VERSIONS:
        raise ValueError(
            "Checkpoint decoder config has unknown arch_version. "
            f"Expected one of {sorted(VALID_ARCH_VERSIONS)!r}, got {arch_version!r}. "
            "Re-train or load a checkpoint produced by the current architecture."
        )
    return dict(config)


def _guard_fine_encoder_match(config: dict, decoder) -> None:
    """Reject loading a checkpoint into a decoder built for the other fine_encoder arm.

    The cnn and mobilevit arms have disjoint decoder parameters (cnn has
    ``refiner.encoder``; mobilevit has ``mvit_encoder.*``), so the weights of
    one arm cannot be loaded into the other. Pre-field checkpoints (no
    ``fine_encoder`` key) were all trained on the cnn arm, so missing is
    treated as "cnn". Only applies to the llm_as_repr family.
    """
    if not str(config.get("arch_version", "")).startswith("llm_as_repr"):
        return
    ckpt_arm = str(config.get("fine_encoder", "cnn"))
    decoder_arm = str(getattr(decoder, "fine_encoder", "cnn"))
    if ckpt_arm != decoder_arm:
        raise ValueError(
            "Checkpoint fine_encoder arm does not match the decoder being "
            f"loaded into. Checkpoint was trained with fine_encoder={ckpt_arm!r}, "
            f"but the decoder uses fine_encoder={decoder_arm!r}. The cnn and "
            "mobilevit arms have disjoint parameters and cannot cross-load; "
            "re-train or load a checkpoint produced by the matching arm."
        )


def _build_decoder_from_config(config: dict, device):
    """Reconstruct the right decoder class from a validated config dict."""
    arch = config["arch_version"]
    if isinstance(arch, str) and arch.startswith("llm_as_repr"):
        from roadseg.attributes import DEFAULT_META
        from roadseg.llm_as_repr import LLMAsReprDecoder

        # Legacy checkpoints predate the self-describing schema fields. They
        # were all the 2-attribute (driv, vul) model, so default to that and
        # derive the question text from DEFAULT_META.
        axis_names = tuple(config.get("axis_names", ("driv", "vul")))
        questions = tuple(config.get(
            "questions",
            tuple(DEFAULT_META.get(n, {}).get("question", n) for n in axis_names),
        ))
        high_is_good = tuple(config.get("high_is_good", (True, False)))

        return LLMAsReprDecoder(
            text_dim=int(config["text_dim"]),
            decoder_channels=int(config["decoder_channels"]),
            k_per_axis=tuple(int(k) for k in config["k_per_axis"]),
            axis_names=axis_names,
            questions=questions,
            high_is_good=high_is_good,
            head_type=str(config.get("head_type", "corn")),
            input_mlp_mid_dim=int(config.get("input_mlp_mid_dim", 256)),
            rgb_skip_channels=int(config.get("rgb_skip_channels", 64)),
            decoder_upsample=int(config.get("decoder_upsample", 8)),
            points_per_step=int(config.get("points_per_step", 2048)),
            subdivision_steps=(
                int(config["subdivision_steps"])
                if config.get("subdivision_steps") is not None else None
            ),
            fine_encoder_channels=int(config.get("fine_encoder_channels", 128)),
            # Pre-field checkpoints lack fine_encoder; they were all trained on
            # the cnn arm (the only arm that existed), so default to "cnn".
            fine_encoder=str(config.get("fine_encoder", "cnn")),
            # Pre-field checkpoints lack ablate_pointrend; they all ran the full
            # refiner, so default to False.
            ablate_pointrend=bool(config.get("ablate_pointrend", False)),
        ).to(device)

    raise RuntimeError(
        f"Unsupported arch_version {arch!r}; expected one of {sorted(VALID_ARCH_VERSIONS)!r}."
    )


def load_checkpoint_bundle(checkpoint_path: str, max_image_pixels: int | None = None):
    """Rebuild model/tokenizer/decoder and load the saved trainable weights."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model_name = checkpoint.get("model_name", DEFAULT_MODEL_NAME)
    config = _validated_decoder_config(checkpoint["decoder_config"])
    is_frozen_family = config["arch_version"].startswith("llm_as_repr")

    model, tokenizer = load_model_and_tokenizer(
        model_name=model_name, max_image_pixels=max_image_pixels,
        unfreeze_embeddings=not is_frozen_family,
        finetune_vision_layers=not is_frozen_family,
    )
    # Restore the tap layer the decoder was trained against (see
    # save_checkpoint). Older checkpoints lack the key; they were all
    # trained at the default ratio 0.6, which the loader just applied.
    saved_tap_idx = checkpoint.get("llm_tap_layer_idx")
    if saved_tap_idx is not None:
        model._llm_tap_layer_idx = int(saved_tap_idx)
    load_trainable_model_state_dict(model, checkpoint["model_trainable_state"])

    decoder = _build_decoder_from_config(config, resolve_model_runtime_device(model))
    _guard_fine_encoder_match(config, decoder)
    missing_keys, unexpected_keys = decoder.load_state_dict(checkpoint["decoder_state"], strict=False)

    # Aux-probe keys (added in Task 10) may be absent in pre-Task-10
    # checkpoints. Allow this specific case: aux heads will be
    # fresh-initialized and trained from scratch. Any other missing key
    # still indicates a genuine arch mismatch and raises.
    AUX_KEY_PREFIXES = ("aux_norm.", "aux_driv_head.", "aux_vuln_head.")
    non_aux_missing = [
        k for k in missing_keys
        if not any(k.startswith(p) for p in AUX_KEY_PREFIXES)
    ]
    if non_aux_missing or unexpected_keys:
        raise RuntimeError(
            "Decoder checkpoint weights are incompatible with the persisted decoder config. "
            f"missing_keys={non_aux_missing} unexpected_keys={unexpected_keys}"
        )
    if missing_keys:
        print(
            f"CHECKPOINT_AUX_FRESH_INIT loaded old checkpoint without "
            f"aux-probe weights ({len(missing_keys)} aux keys); aux heads "
            f"will use fresh random initialization."
        )

    return model, tokenizer, decoder, checkpoint


def load_last_checkpoint(checkpoint_path: str):
    """Convenience wrapper for inference code that only needs model artifacts."""
    model, tokenizer, decoder, _ = load_checkpoint_bundle(
        checkpoint_path=checkpoint_path,
    )
    model.eval()
    decoder.eval()
    return model, tokenizer, decoder
