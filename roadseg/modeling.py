"""Model-loading and tensor plumbing between Qwen and the segmentation decoder."""

from contextlib import nullcontext

import torch
from unsloth import FastVisionModel

from roadseg.config import DEFAULT_MODEL_NAME

_MID_LAYER_IDX_PRINTED = False

# Default fraction of LLM depth at which to tap the hidden state. Override
# per run via the ``--llm-tap-ratio`` CLI flag → ``TrainingConfig.llm_tap_ratio``
# → ``load_model_and_tokenizer(llm_tap_ratio=...)``. The resolved layer
# index is stored on the model as ``model._llm_tap_layer_idx`` so both the
# forward hook and ``truncate_llm_at_tap`` read the same source of truth.
_DEFAULT_LLM_TAP_RATIO = 0.6


def _compute_llm_tap_layer_idx(num_layers: int, ratio: float) -> int:
    """Resolve the LLM tap layer index from a depth ratio in [0, 1]."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"llm_tap_ratio must be in [0, 1], got {ratio}")
    idx = int(round(ratio * num_layers))
    return max(0, min(idx, num_layers - 1))


def maybe_no_grad(no_grad: bool):
    """Return a context manager that conditionally disables gradients."""
    return torch.no_grad() if no_grad else nullcontext()


def autocast_context(device: torch.device):
    """Enable bfloat16 autocast on CUDA, otherwise do nothing."""
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def load_model_and_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    max_image_pixels: int | None = None,
    *,
    unfreeze_embeddings: bool = True,
    finetune_vision_layers: bool = True,
    truncate_llm_after_tap: bool = False,
    llm_tap_ratio: float = _DEFAULT_LLM_TAP_RATIO,
):
    """Load Qwen through Unsloth and apply the LoRA finetuning recipe.

    ``max_image_pixels`` caps the area (W*H) of the *resized* image fed to the
    vision encoder. Qwen-VL ships uncapped (longest_edge ~16M px²), so 1280×720
    CARLA frames produce a 44×80 vision grid → 880 LM tokens after merge.
    Capping at e.g. 960*540 cuts the grid to 33×60 → ~495 tokens and drops
    self-attention activation memory ~4×. ``None`` keeps the default cap.

    ``unfreeze_embeddings`` (default True) keeps the historical behaviour where
    input/output embedding weights become trainable. Direction B sets this to
    False because it adds no new tokens (spec 2026-05-21 § 2).

    ``finetune_vision_layers`` (default True) keeps the historical behaviour
    where PEFT adds LoRA adapters to vision layers. Direction B sets this to
    False so the visual backbone has no trainable params at all — base ViT
    stays frozen by PEFT and no vision-side LoRA modules are built.
    """
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_name,
    )
    if max_image_pixels is not None:
        if max_image_pixels <= 0:
            raise ValueError(f"max_image_pixels must be > 0, got {max_image_pixels}")
        # The fast Qwen image processor reads bounds from ``size['longest_edge']``.
        # Keep ``shortest_edge`` low so unusually small images aren't upscaled.
        tokenizer.image_processor.size = {
            "longest_edge": int(max_image_pixels),
            "shortest_edge": 128 * 128,
        }

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=bool(finetune_vision_layers),
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )

    if unfreeze_embeddings:
        model.get_input_embeddings().weight.requires_grad = True
        model.get_output_embeddings().weight.requires_grad = True
    FastVisionModel.for_training(model)
    stack_for_tap = resolve_llm_decoder_stack(model)
    model._llm_tap_layer_idx = _compute_llm_tap_layer_idx(
        len(stack_for_tap), llm_tap_ratio
    )
    if truncate_llm_after_tap:
        original, kept = truncate_llm_at_tap(model)
        print(
            f"[load_model_and_tokenizer] Truncated LLM decoder stack: "
            f"{original} -> {kept} layers "
            f"(tap_ratio={llm_tap_ratio:.2f}, layers {kept}..{original - 1} removed)."
        )
    return model, tokenizer


def freeze_vision_lora(model) -> int:
    """Freeze all LoRA parameters inside the visual backbone.

    Returns the number of parameter tensors frozen.
    """
    frozen = 0
    for name, param in model.named_parameters():
        lowered = name.lower()
        if "visual" in lowered and "lora" in lowered and param.requires_grad:
            param.requires_grad = False
            frozen += 1
    return frozen


def freeze_entire_vlm(model) -> int:
    """Freeze every trainable parameter inside the VLM (vision LoRA + LLM LoRA + new-token embeddings).

    Used by the diagnostic frozen-VLM control test: with everything in the
    VLM frozen, the decoder sees Qwen-original hidden states plus tiny
    random new-token-embedding perturbations. If the model still
    converges to the same val/miou, the VLM (as a whole) is contributing
    essentially nothing.

    NOTE: This function freezes BOTH vision and LLM LoRA. The genuinely
    "LLM-only freeze, vision LoRA trainable" ablation is not implemented;
    see docs/development.md 2026-05-20 "three correctness fixes".
    """
    frozen = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.requires_grad = False
            frozen += 1
    return frozen


def freeze_entire_llm(model) -> int:
    """Freeze every parameter in the LLM portion of a FastVisionModel/PEFT model.

    Mirrors :func:`freeze_entire_vlm`. Works post-hoc: LoRA modules
    on the LLM remain attached for state-dict consistency, but their
    ``requires_grad`` is set to False so the optimizer ignores them. The
    LLM is still used for forward (its hidden states are the decoder's
    primary representation) — only training of LLM parameters is disabled.

    Returns the total number of parameters frozen.
    """
    # Resolve the LLM module. The attribute depth depends on whether the model
    # is bare, PEFT-wrapped, or Unsloth-FastVisionModel-wrapped:
    #   bare:                                    .language_model
    #   PEFT-wrapped:                  .base_model.model.language_model
    #   PEFT + FastVisionModel:        .base_model.model.model.language_model
    candidate_paths = (
        ("language_model",),
        ("model", "language_model"),
        ("model", "model", "language_model"),
        ("base_model", "model", "language_model"),
        ("base_model", "model", "model", "language_model"),
    )
    llm = None
    for path in candidate_paths:
        cur = model
        for attr in path:
            if not hasattr(cur, attr):
                cur = None
                break
            cur = getattr(cur, attr)
        if cur is not None:
            llm = cur
            break
    if llm is None:
        raise AttributeError(
            "freeze_entire_llm: could not locate .language_model on the model. "
            "Tried paths: " + ", ".join(".".join(p) for p in candidate_paths)
        )
    n = 0
    for p in llm.parameters():
        if p.requires_grad:
            p.requires_grad_(False)
        n += p.numel()
    return n


def prepare_model_inputs(tokenizer, messages: list[dict] | list[list[dict]], model_device: torch.device) -> dict:
    """Tokenize chat messages and move all tensors to the model device.

    ``padding=True`` enables right-padding to the longest sequence in the
    batch; required for B>1 so the processor can stack per-sample
    ``input_ids`` into a single tensor. At B=1 ``padding=True`` is a no-op
    (no other sequence to pad against).
    """
    try:
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            return_assistant_tokens_mask=True,
            padding=True,
        )
    except TypeError:
        print("we dont have assistant token mask ;(")
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        )

    return {
        key: (value.to(model_device) if torch.is_tensor(value) else value)
        for key, value in inputs.items()
    }


def _normalize_device_spec(device_spec) -> torch.device | None:
    """Convert heterogeneous device-map values into a torch.device when possible."""
    if device_spec is None:
        return None
    if isinstance(device_spec, torch.device):
        return device_spec
    if isinstance(device_spec, int):
        return torch.device(f"cuda:{device_spec}")
    if isinstance(device_spec, str):
        if device_spec in {"disk", "meta"}:
            return None
        try:
            return torch.device(device_spec)
        except (TypeError, ValueError, RuntimeError):
            return None
    return None


def resolve_model_runtime_device(model, require_cuda: bool = False) -> torch.device:
    """Resolve the actual execution device for tensors sent into an accelerate-managed model."""
    runtime_device = None
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        normalized_devices = [_normalize_device_spec(device_spec) for device_spec in hf_device_map.values()]
        normalized_devices = [device for device in normalized_devices if device is not None]
        for device in normalized_devices:
            if device.type == "cuda":
                runtime_device = device
                break
        if runtime_device is None and normalized_devices:
            runtime_device = normalized_devices[0]

    if runtime_device is None:
        parameters = getattr(model, "parameters", None)
        if callable(parameters):
            for param in parameters():
                if isinstance(param, torch.Tensor) and param.device.type != "meta":
                    runtime_device = param.device
                    break

    if runtime_device is None:
        buffers = getattr(model, "buffers", None)
        if callable(buffers):
            for buffer in buffers():
                if isinstance(buffer, torch.Tensor) and buffer.device.type != "meta":
                    runtime_device = buffer.device
                    break

    if runtime_device is None:
        runtime_device = _normalize_device_spec(getattr(model, "device", None))

    if runtime_device is None:
        runtime_device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    if require_cuda and torch.cuda.is_available() and runtime_device.type != "cuda":
        raise RuntimeError(
            "Loaded model does not expose a CUDA execution device. "
            "This usually means Unsloth loaded the model with CPU/offload-only placement. "
            "Free GPU memory or load with an explicit CUDA device_map before training."
        )
    return runtime_device


def _resolve_attr_path(root, path: str):
    """Safely walk a dotted attribute path, returning `None` if any hop is missing."""
    current = root
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def resolve_visual_backbone(model):
    """Find the visual backbone across slightly different Unsloth/Qwen wrappers."""
    candidate_paths = (
        "model.visual",
        "model.model.visual",
        "base_model.model.visual",
        "base_model.model.model.visual",
        "visual",
    )
    for path in candidate_paths:
        visual = _resolve_attr_path(model, path)
        if visual is not None:
            return visual
    raise RuntimeError(
        "Could not locate the visual backbone on the loaded model. "
        f"Checked: {', '.join(candidate_paths)}"
    )


# Per-model cache so `resolve_llm_decoder_stack` only scans once per process.
# Keyed by `id(model)`. We store the ModuleList in a plain dict (not on the
# model via attribute assignment) to avoid `nn.Module.__setattr__` registering
# the ModuleList a second time as a child of the model.
_DECODER_STACK_CACHE: dict[int, torch.nn.ModuleList] = {}


def resolve_llm_decoder_stack(model) -> torch.nn.ModuleList:
    """Find the LLM's transformer-decoder ``ModuleList`` across Unsloth/PEFT wrappers.

    Tries canonical attribute paths in order. If no path matches, falls
    back to a structural scan: walks ``model.named_modules()`` and picks
    the longest ``nn.ModuleList`` of homogeneous block instances whose
    path does NOT contain ``visual`` / ``vision`` (those are the vision
    encoder's block list, not the LLM's). Caches the resolved stack on
    a per-process dict keyed by ``id(model)`` so subsequent calls (e.g.
    once per training step) are O(1) lookups, not full ``named_modules``
    walks — and the fallback-scan print only fires once. Raises
    ``RuntimeError`` only if both probe and fallback fail.

    Spec § 2.3.
    """
    cached = _DECODER_STACK_CACHE.get(id(model))
    if cached is not None:
        return cached

    candidate_paths = (
        "model.model.language_model.model.layers",
        "model.language_model.model.layers",
        "model.model.layers",
        "model.language_model.layers",
        "base_model.model.model.language_model.model.layers",
        "base_model.model.model.language_model.layers",
        "base_model.model.language_model.model.layers",
        "base_model.model.model.layers",
        "base_model.model.model.model.language_model.model.layers",
        "base_model.model.model.model.layers",
    )
    for path in candidate_paths:
        node = model
        ok = True
        for attr in path.split("."):
            if not hasattr(node, attr):
                ok = False
                break
            node = getattr(node, attr)
        if ok and isinstance(node, torch.nn.ModuleList) and len(node) > 0:
            _DECODER_STACK_CACHE[id(model)] = node
            return node

    # Fallback: structural scan. Find the largest non-visual ModuleList of
    # homogeneous block instances. The LLM decoder is reliably the longest
    # ModuleList in the model excluding the vision encoder.
    best_name: str | None = None
    best_list: torch.nn.ModuleList | None = None
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.ModuleList) or len(module) == 0:
            continue
        if "visual" in name.lower() or "vision" in name.lower():
            continue
        first_type = type(module[0])
        if not all(isinstance(m, first_type) for m in module):
            continue
        if best_list is None or len(module) > len(best_list):
            best_name = name
            best_list = module
    if best_list is not None:
        print(
            f"[resolve_llm_decoder_stack] Fallback structural scan picked "
            f"'{best_name}' (length {len(best_list)}, first block type "
            f"{type(best_list[0]).__name__}). Consider adding this path to "
            f"candidate_paths in roadseg/modeling.py to skip the scan next time."
        )
        _DECODER_STACK_CACHE[id(model)] = best_list
        return best_list

    raise RuntimeError(
        "Could not resolve the LLM decoder stack on the given model. "
        f"Tried paths: {candidate_paths}, then a structural scan over "
        "model.named_modules(). Inspect the model with "
        "`model.named_modules()` (or run scripts/find_llm_decoder_stack.py) "
        "and add the working path to candidate_paths."
    )


def resolve_spatial_merge_size(model) -> int:
    """Read the visual backbone's spatial merge factor."""
    visual = resolve_visual_backbone(model)
    return int(getattr(visual, "spatial_merge_size", 2))


def truncate_llm_at_tap(model) -> tuple[int, int]:
    """Drop LLM decoder layers downstream of the mid-layer hidden-state tap.

    ``forward_vlm_with_features_and_logits`` captures the LLM hidden state at
    ``mid_idx = round(llm_tap_ratio * num_layers)`` and feeds *that* tensor to
    the decoder. Layers strictly above ``mid_idx`` are downstream of the tap,
    so their outputs cannot influence the loss, and their LoRA adapters never
    receive gradient (B stays at zero-init ⇒ ΔW = 0 exactly). Removing them
    eliminates ~38% of LLM forward+backward compute with bit-identical
    captured-tensor outputs.

    The mutation is in-place on the resolved ``nn.ModuleList``. After this
    call, ``forward_vlm_with_features_and_logits`` taps the last remaining
    layer (signalled via ``model._llm_tap_layer_idx``).

    Returns ``(original_num_layers, kept_num_layers)``.
    """
    stack = resolve_llm_decoder_stack(model)
    original = len(stack)
    mid_idx = getattr(model, "_llm_tap_layer_idx", None)
    if mid_idx is None:
        # Direct callers (e.g. tests) that bypass ``load_model_and_tokenizer``.
        mid_idx = _compute_llm_tap_layer_idx(original, _DEFAULT_LLM_TAP_RATIO)
        model._llm_tap_layer_idx = mid_idx
    mid_idx = int(mid_idx)
    kept = mid_idx + 1
    if kept >= original:
        return (original, kept)
    del stack[kept:]
    cfg = getattr(model, "config", None)
    for cfg_obj in (cfg, getattr(cfg, "text_config", None)) if cfg is not None else ():
        if cfg_obj is None:
            continue
        if hasattr(cfg_obj, "num_hidden_layers"):
            cfg_obj.num_hidden_layers = kept
        # Qwen3.5 is a hybrid model: ``config.layer_types`` is a per-layer
        # list of ``"linear_attention"`` or ``"full_attention"``. The cache
        # uses ``last_linear_layer = layer_types.rindex("linear_attention")``
        # and then indexes ``conv_states[last_linear_layer]`` — which is
        # allocated to ``num_hidden_layers``. If we shrink num_hidden_layers
        # without truncating layer_types, the rindex finds a layer past the
        # new stack and the cache dereferences out-of-range. Only triggers
        # under ``use_cache=True`` (eval forward), which is why this slipped
        # past the train-mode smoke test.
        if hasattr(cfg_obj, "layer_types") and isinstance(cfg_obj.layer_types, list):
            cfg_obj.layer_types = cfg_obj.layer_types[:kept]
    return (original, kept)


def resolve_patch_size(model) -> int:
    """Read the visual backbone's patch size (defaults to Qwen3-VL's 16)."""
    visual = resolve_visual_backbone(model)
    return int(getattr(visual, "patch_size", 16))


def forward_vlm_with_features_and_logits(
    model,
    inputs: dict,
    no_grad: bool = False,
) -> tuple[None, torch.Tensor, torch.Tensor]:
    """Run the VLM once while capturing the LLM mid-layer hidden state and logits.

    The first tuple element is always ``None``: the kept ``llm_as_repr``
    decoder reads only ``last_hidden`` (the LLM tap) plus the raw RGB image,
    so vision-feature gathering was removed. The 3-tuple shape is preserved
    so existing callers keep unpacking ``(_, last_hidden, logits)``.
    """
    captured_last_hidden: dict[str, torch.Tensor | None] = {"value": None}
    hook_handles = []

    decoder_stack = resolve_llm_decoder_stack(model)
    num_layers = len(decoder_stack)
    # The tap layer index is normally set by load_model_and_tokenizer (from
    # the configured llm_tap_ratio) and survives truncate_llm_at_tap. Fall
    # back to the default ratio for direct callers (e.g. tests) that
    # bypass load_model_and_tokenizer.
    mid_idx = getattr(model, "_llm_tap_layer_idx", None)
    if mid_idx is None:
        mid_idx = _compute_llm_tap_layer_idx(num_layers, _DEFAULT_LLM_TAP_RATIO)
    mid_idx = max(0, min(int(mid_idx), num_layers - 1))

    # Print once per process so the chosen index is visible in the training
    # log (spec § 5.7 sanity check). Module-level flag avoids spam.
    global _MID_LAYER_IDX_PRINTED
    if not globals().get("_MID_LAYER_IDX_PRINTED", False):
        depth_pct = 100.0 * mid_idx / max(num_layers - 1, 1)
        print(
            f"[forward_vlm_with_features_and_logits] LLM mid-layer hidden "
            f"capture at layer index {mid_idx} of {num_layers} "
            f"(~{depth_pct:.1f}% depth)."
        )
        _MID_LAYER_IDX_PRINTED = True

    def capture_mid_layer_hidden(_module, _input, module_output):
        out = module_output[0] if isinstance(module_output, tuple) else module_output
        if torch.is_tensor(out):
            captured_last_hidden["value"] = out

    hook_handles.append(
        decoder_stack[mid_idx].register_forward_hook(capture_mid_layer_hidden)
    )
    model_device = resolve_model_runtime_device(model)
    try:
        with maybe_no_grad(no_grad), autocast_context(model_device):
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"],
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                return_dict=True,
            )
    finally:
        for handle in hook_handles:
            handle.remove()

    last_hidden = captured_last_hidden["value"]
    if last_hidden is None:
        raise RuntimeError("Failed to capture final hidden states before LM head.")
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model forward did not return logits.")
    return None, last_hidden, logits


def _resolve_text_dim(model) -> int:
    """Pull the LLM hidden size from the loaded model's config, robustly.

    HF VL configs put the language-side hidden size at different paths
    depending on the variant. Try the common ones in order.
    """
    cfg = model.config
    for path in (
        ("hidden_size",),
        ("text_config", "hidden_size"),
        ("language_config", "hidden_size"),
        ("llm_config", "hidden_size"),
    ):
        node = cfg
        ok = True
        for attr in path:
            if not hasattr(node, attr):
                ok = False
                break
            node = getattr(node, attr)
        if ok and isinstance(node, int):
            return int(node)
    raise RuntimeError(
        "Could not resolve LLM hidden_size from model.config. Tried: "
        "hidden_size, text_config.hidden_size, language_config.hidden_size, "
        "llm_config.hidden_size. Inspect the config with "
        "`print(model.config)` and pass text_dim= explicitly to the decoder builder."
    )


def build_llm_as_repr_decoder(
    model,
    *,
    schema,
    text_dim: int | None = None,
    decoder_channels: int = 128,
    dropout: float = 0.0,
    head_type: str = "corn",
    input_mlp_mid_dim: int = 256,
    rgb_skip_channels: int = 64,
    decoder_upsample: int = 8,
    fine_encoder: str = "cnn",
    # PointRend refiner knobs (spec 2026-05-22 § 3.5). Defaults match
    # LLMAsReprDecoder/TrainingConfig.
    fine_encoder_channels: int = 128,
    point_head_fc_dim: int = 256,
    point_head_num_fc: int = 3,
    coarse_pred_each_layer: bool = True,
    subdivision_steps: int | None = None,
    points_per_step: int = 2048,
    oversample_k: int = 3,
    importance_beta: float = 0.75,
    ablate_pointrend: bool = False,
) -> "LLMAsReprDecoder":
    """Construct the Direction B spatial decoder (spec 2026-05-21 § 3).

    ``text_dim`` must come from a recent ``last_hidden.shape[-1]`` (best
    practice). If omitted, falls back to ``_resolve_text_dim(model)``.
    ``decoder_channels`` (= C in the spec) defaults to 128.
    ``head_type`` selects the ordinal head mechanism (CORAL spec §4):
    ``"corn"`` (default), ``"coral_strict"`` or ``"coral_relaxed"``.
    ``input_mlp_mid_dim`` / ``rgb_skip_channels`` / ``decoder_upsample`` are
    the v2 RGB-skip decoder knobs (spec 2026-05-28). The remaining kwargs
    configure the PointRend refiner; before 2026-06-04 they were silently
    dropped here, so the CLI flags never reached the decoder.
    """
    from roadseg.llm_as_repr import LLMAsReprDecoder

    nominal_bias = None
    if head_type == "nominal":
        from roadseg.attributes import build_per_axis_rank_bias_prior
        prior = build_per_axis_rank_bias_prior(schema)
        nominal_bias = [prior.get(n) for n in schema.names]

    if text_dim is None:
        text_dim = _resolve_text_dim(model)
    runtime_device = resolve_model_runtime_device(model)
    decoder = LLMAsReprDecoder(
        text_dim=int(text_dim),
        decoder_channels=int(decoder_channels),
        k_per_axis=tuple(schema.k_per_axis),
        axis_names=tuple(schema.names),
        questions=tuple(schema.questions),
        high_is_good=tuple(schema.high_is_good),
        nominal_bias_per_axis=nominal_bias,
        dropout=float(dropout),
        patch_size=resolve_patch_size(model),
        spatial_merge_size=resolve_spatial_merge_size(model),
        head_type=str(head_type),
        input_mlp_mid_dim=int(input_mlp_mid_dim),
        rgb_skip_channels=int(rgb_skip_channels),
        decoder_upsample=int(decoder_upsample),
        fine_encoder=str(fine_encoder),
        fine_encoder_channels=int(fine_encoder_channels),
        point_head_fc_dim=int(point_head_fc_dim),
        point_head_num_fc=int(point_head_num_fc),
        coarse_pred_each_layer=bool(coarse_pred_each_layer),
        subdivision_steps=subdivision_steps,
        points_per_step=int(points_per_step),
        oversample_k=int(oversample_k),
        importance_beta=float(importance_beta),
        ablate_pointrend=bool(ablate_pointrend),
    ).to(runtime_device)
    return decoder
