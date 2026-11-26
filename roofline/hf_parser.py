"""Clean-room Hugging Face config.json parser and optional Hub fetcher (stdlib only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from roofline.schemas import FrontendSpec, Modality, ModelSpec

_NON_GATED_MODEL_TYPES = {
    "gpt2",
    "gpt_neo",
    "gpt_neox",
    "gptj",
    "opt",
    "bloom",
    "falcon",
    "whisper",
    "bert",
    "roberta",
    "bart",
}


def _first_int(cfg: dict[str, Any], keys: tuple[str, ...], default: int | None = None) -> int:
    for key in keys:
        val = cfg.get(key)
        if val is not None:
            return int(val)
    if default is not None:
        return default
    raise ValueError(f"Missing required integer field (tried: {', '.join(keys)}).")


def _parse_whisper(
    config: dict[str, Any],
    *,
    name: str,
    model_id: str,
    hf_repo: str,
) -> ModelSpec:
    d_model = _first_int(config, ("d_model", "hidden_size"))
    enc_layers = _first_int(config, ("encoder_layers",))
    dec_layers = _first_int(config, ("decoder_layers",))
    enc_heads = _first_int(config, ("encoder_attention_heads",), d_model // 64)
    dec_heads = _first_int(config, ("decoder_attention_heads",), enc_heads)
    enc_ffn = _first_int(config, ("encoder_ffn_dim",), 4 * d_model)
    dec_ffn = _first_int(config, ("decoder_ffn_dim",), 4 * d_model)
    vocab_size = _first_int(config, ("vocab_size",), 51866)
    num_mel_bins = _first_int(config, ("num_mel_bins",), 128)
    max_source_pos = _first_int(config, ("max_source_positions",), 1500)
    max_target_pos = _first_int(config, ("max_target_positions",), 448)
    tie_emb = bool(config.get("tie_word_embeddings", True))

    # Whisper conv1d frontend (mel -> d_model, k=3; d_model -> d_model, k=3) + sinusoidal/learned pos emb
    conv_params = (num_mel_bins * d_model * 3 + d_model) + (d_model * d_model * 3 + d_model)
    pos_params = max_source_pos * d_model + max_target_pos * d_model

    frontend = FrontendSpec(
        kind="audio",
        num_layers=enc_layers,
        hidden_size=d_model,
        num_heads=enc_heads,
        intermediate_size=enc_ffn,
        gated_mlp=False,
        extra_params=conv_params + pos_params,
        default_tokens=max_source_pos,
    )

    return ModelSpec(
        model_id=model_id,
        name=name,
        modality="asr_enc_dec",
        hidden_size=d_model,
        num_hidden_layers=dec_layers,
        num_attention_heads=dec_heads,
        num_key_value_heads=dec_heads,
        head_dim=d_model // dec_heads,
        intermediate_size=dec_ffn,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        gated_mlp=False,
        has_cross_attention=True,
        max_position_embeddings=max_target_pos,
        hf_repo=hf_repo,
        frontend=frontend,
        audio_chunk_seconds=30.0,
        speech_tokens_per_sec=3.0,
    )


def _parse_audio_frontend(audio_cfg: dict[str, Any], text_hidden: int) -> FrontendSpec:
    d_enc = _first_int(audio_cfg, ("d_model", "hidden_size"))
    layers = _first_int(audio_cfg, ("encoder_layers", "num_hidden_layers", "depth"))
    heads = _first_int(
        audio_cfg, ("encoder_attention_heads", "num_attention_heads", "num_heads"), max(1, d_enc // 64)
    )
    ffn = _first_int(audio_cfg, ("encoder_ffn_dim", "intermediate_size"), 4 * d_enc)
    num_mel_bins = _first_int(audio_cfg, ("num_mel_bins",), 128)
    out_dim = _first_int(audio_cfg, ("output_dim",), text_hidden)
    max_source_pos = _first_int(audio_cfg, ("max_source_positions",), 1500)

    # Conv downsampling stem + projection into LLM hidden dimension
    conv_stem = (num_mel_bins * d_enc * 3) + (d_enc * d_enc * 3)
    projector = d_enc * d_enc + d_enc * out_dim
    return FrontendSpec(
        kind="audio",
        num_layers=layers,
        hidden_size=d_enc,
        num_heads=heads,
        intermediate_size=ffn,
        gated_mlp=False,
        extra_params=conv_stem + projector,
        default_tokens=max_source_pos,
    )


def _parse_vision_frontend(vision_cfg: dict[str, Any], text_hidden: int) -> FrontendSpec:
    d_vis = _first_int(vision_cfg, ("hidden_size", "embed_dim", "d_model"), 1152)
    layers = _first_int(vision_cfg, ("depth", "num_hidden_layers", "num_layers"), 24)
    heads = _first_int(vision_cfg, ("num_heads", "num_attention_heads"), max(1, d_vis // 64))
    ffn = _first_int(vision_cfg, ("intermediate_size", "mlp_dim"), 4 * d_vis)
    patch_size = _first_int(vision_cfg, ("patch_size",), 14)
    in_chans = _first_int(vision_cfg, ("in_chans", "num_channels"), 3)
    merge_size = _first_int(vision_cfg, ("spatial_merge_size",), 2)
    out_dim = _first_int(vision_cfg, ("out_hidden_size",), text_hidden)

    # Patch embedding + multimodal spatial merger/projector MLP
    patch_embed = in_chans * patch_size * patch_size * d_vis
    merged_dim = d_vis * (merge_size * merge_size)
    projector = merged_dim * merged_dim + merged_dim * out_dim
    # Qwen2.5-VL uses SwiGLU in its ViT when intermediate_size is non-4x (e.g. 3420 for d=1280)
    gated_vis = ffn < int(3.2 * d_vis)
    return FrontendSpec(
        kind="vision",
        num_layers=layers,
        hidden_size=d_vis,
        num_heads=heads,
        intermediate_size=ffn,
        gated_mlp=gated_vis,
        extra_params=patch_embed + projector,
        default_tokens=576,  # ~672x672 or 560x560 image patch tokens before/after merge
    )


def parse_hf_config(
    config: dict[str, Any],
    *,
    name: str | None = None,
    model_id: str | None = None,
    hf_repo: str = "",
) -> ModelSpec:
    """Parse any standard Hugging Face config.json dictionary into a ModelSpec."""
    if not isinstance(config, dict):
        raise ValueError("Hugging Face config must be a JSON object.")

    model_type = str(config.get("model_type", "")).lower()
    inferred_name = name or hf_repo or config.get("_name_or_path") or model_type or "Custom HF Model"
    inferred_id = model_id or inferred_name.lower().replace("/", "-").replace(" ", "-")

    # 1. Encoder-Decoder ASR (Whisper family)
    if model_type == "whisper" or (
        "encoder_layers" in config and "decoder_layers" in config and "d_model" in config
    ):
        return _parse_whisper(config, name=inferred_name, model_id=inferred_id, hf_repo=hf_repo)

    # 2. Unwrap nested thinker_config (e.g. Qwen3-ASR / Qwen-Omni) or text_config (VLMs)
    root = config.get("thinker_config", config)
    text_cfg = root.get("text_config", root) if isinstance(root, dict) else config
    if not isinstance(text_cfg, dict):
        raise ValueError("Nested text_config must be a JSON object.")

    hidden_size = _first_int(text_cfg, ("hidden_size", "n_embd", "d_model"))
    num_layers = _first_int(text_cfg, ("num_hidden_layers", "n_layer", "num_layers"))
    num_heads = _first_int(text_cfg, ("num_attention_heads", "n_head", "num_heads"))
    num_kv_heads = _first_int(
        text_cfg,
        ("num_key_value_heads", "num_kv_heads", "n_head_kv"),
        default=num_heads,
    )
    if num_heads <= 0 or num_kv_heads <= 0:
        raise ValueError("Attention head counts must be positive integers.")

    head_dim = _first_int(text_cfg, ("head_dim",), default=hidden_size // num_heads)
    intermediate_size = _first_int(
        text_cfg,
        ("intermediate_size", "n_inner", "ffn_dim"),
        default=4 * hidden_size,
    )
    vocab_size = _first_int(
        text_cfg,
        ("vocab_size",),
        default=int(config.get("vocab_size", 32000)),
    )
    max_pos = _first_int(
        text_cfg,
        ("max_position_embeddings", "n_positions", "seq_length"),
        default=32768,
    )
    tie_emb = bool(text_cfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))

    text_type = str(text_cfg.get("model_type", model_type)).lower()
    gated_mlp = text_type not in _NON_GATED_MODEL_TYPES

    # 3. Detect multimodal frontends (Audio-LLM or VLM)
    frontend: FrontendSpec | None = None
    modality: Modality = "llm"

    audio_cfg = root.get("audio_config") if isinstance(root, dict) else None
    vision_cfg = root.get("vision_config") if isinstance(root, dict) else None
    if not audio_cfg and "audio_config" in config:
        audio_cfg = config["audio_config"]
    if not vision_cfg and "vision_config" in config:
        vision_cfg = config["vision_config"]

    if isinstance(audio_cfg, dict) and audio_cfg:
        frontend = _parse_audio_frontend(audio_cfg, hidden_size)
        modality = "asr_llm"
    elif isinstance(vision_cfg, dict) and vision_cfg:
        frontend = _parse_vision_frontend(vision_cfg, hidden_size)
        modality = "vlm"

    return ModelSpec(
        model_id=inferred_id,
        name=inferred_name,
        modality=modality,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        gated_mlp=gated_mlp,
        has_cross_attention=False,
        max_position_embeddings=max_pos,
        hf_repo=hf_repo,
        frontend=frontend,
    )


def parse_hf_config_json(
    raw_json: str,
    *,
    name: str | None = None,
    model_id: str | None = None,
    hf_repo: str = "",
) -> ModelSpec:
    """Parse a raw JSON string of a Hugging Face config.json."""
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid config.json content: {exc}") from exc
    return parse_hf_config(parsed, name=name, model_id=model_id, hf_repo=hf_repo)


def fetch_hf_config(repo_id: str, *, timeout: float = 10.0) -> ModelSpec:
    """Fetch public config.json from Hugging Face Hub using Python stdlib only."""
    cleaned = repo_id.strip().strip("/")
    if not cleaned or "/" not in cleaned:
        raise ValueError("Expected Hugging Face repo ID in 'org/model' format (e.g. 'Qwen/Qwen3-1.7B').")

    url = f"https://huggingface.co/{cleaned}/resolve/main/config.json"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "edge-roofline-lab/0.1.0 (clean-room-analytical-estimator)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Hugging Face Hub returned HTTP {exc.code} for {cleaned}.") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc

    return parse_hf_config_json(raw, name=cleaned.split("/")[-1], hf_repo=cleaned)
