"""Unit tests for Hugging Face config.json parsing across LLM, VLM, and ASR architectures."""

from __future__ import annotations

import json

import pytest

from roofline.hf_parser import fetch_hf_config, parse_hf_config, parse_hf_config_json
from roofline.presets import load_model_presets


def test_parse_all_builtin_presets():
    models = load_model_presets()
    assert set(models.keys()) == {
        "qwen3-1.7b",
        "qwen3-8b",
        "llama-3.2-3b",
        "whisper-large-v3-turbo",
        "qwen3-asr-0.6b",
        "qwen2.5-vl-3b",
    }
    assert models["qwen3-1.7b"].modality == "llm"
    assert models["qwen3-1.7b"].attention_type == "GQA (16:8)"
    assert models["qwen3-8b"].tie_word_embeddings is False
    assert models["llama-3.2-3b"].tie_word_embeddings is True
    assert models["whisper-large-v3-turbo"].modality == "asr_enc_dec"
    assert models["whisper-large-v3-turbo"].has_cross_attention is True
    assert models["qwen3-asr-0.6b"].modality == "asr_llm"
    assert models["qwen3-asr-0.6b"].head_dim == 128
    assert models["qwen3-asr-0.6b"].hidden_size == 1024
    assert models["qwen2.5-vl-3b"].modality == "vlm"
    assert models["qwen2.5-vl-3b"].frontend is not None
    assert models["qwen2.5-vl-3b"].frontend.kind == "vision"


def test_parse_legacy_gpt2_style_config():
    gpt2_cfg = {
        "model_type": "gpt2",
        "n_embd": 768,
        "n_layer": 12,
        "n_head": 12,
        "vocab_size": 50257,
        "n_positions": 1024,
        "tie_word_embeddings": True,
    }
    spec = parse_hf_config(gpt2_cfg, name="GPT-2 Small")
    assert spec.modality == "llm"
    assert spec.gated_mlp is False
    assert spec.hidden_size == 768
    assert spec.num_hidden_layers == 12
    assert spec.num_key_value_heads == 12
    assert spec.attention_type == "MHA (12)"
    assert spec.intermediate_size == 3072


def test_parse_nested_vlm_text_config():
    vlm_cfg = {
        "model_type": "llava",
        "text_config": {
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 14336,
            "vocab_size": 32000,
        },
        "vision_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "intermediate_size": 4096,
            "patch_size": 14,
        },
    }
    spec = parse_hf_config_json(json.dumps(vlm_cfg), name="Custom-VLM")
    assert spec.modality == "vlm"
    assert spec.frontend is not None
    assert spec.frontend.num_layers == 24
    assert spec.num_key_value_heads == 8


def test_parse_invalid_inputs_raise():
    with pytest.raises(ValueError):
        parse_hf_config_json("{not valid json")
    with pytest.raises(ValueError):
        parse_hf_config({"model_type": "llama"})  # missing required hidden_size
    with pytest.raises(ValueError):
        fetch_hf_config("invalid-repo-without-slash")
