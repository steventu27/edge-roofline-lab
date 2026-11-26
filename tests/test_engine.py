"""Unit tests for Roofline, KV-Cache, OOM boundary, RTF, and Rank-Adaptive SVD formulas."""

from __future__ import annotations

import math

import pytest

from roofline.engine import (
    BYTES_PER_GIB,
    DEFAULT_CONTEXT_GRID,
    analyze,
    context_scaling_curve,
    count_backbone_params,
    count_frontend_params,
    count_vocab_params,
)
from roofline.presets import get_hardware_preset, get_model_preset
from roofline.schemas import CompressionRecipe


@pytest.mark.parametrize(
    ("model_id", "expected_min_b", "expected_max_b"),
    [
        ("qwen3-1.7b", 1.70, 1.75),
        ("qwen3-8b", 8.15, 8.25),
        ("llama-3.2-3b", 3.18, 3.25),
        ("whisper-large-v3-turbo", 0.79, 0.83),
        ("qwen3-asr-0.6b", 0.74, 0.82),
        ("qwen2.5-vl-3b", 3.70, 3.82),
    ],
)
def test_published_parameter_counts_match_first_principles(
    model_id: str, expected_min_b: float, expected_max_b: float
):
    model = get_model_preset(model_id)
    total_params = (
        count_backbone_params(model)
        + count_vocab_params(model, None)[0]
        + count_frontend_params(model)
    )
    total_b = total_params / 1e9
    assert expected_min_b <= total_b <= expected_max_b, (
        f"{model_id}: got {total_b:.3f}B, expected [{expected_min_b}, {expected_max_b}]B"
    )


def test_gqa_kv_cache_exact_formula_and_linear_scaling():
    model = get_model_preset("qwen3-1.7b")
    hw = get_hardware_preset("apple-m4-24gb")
    recipe = CompressionRecipe(name="W4A16 + KV8", weight_bits=4, activation_bits=16, kv_bits=8, vocab_bits=8)

    curve = context_scaling_curve(model, hw, recipe, context_lengths=DEFAULT_CONTEXT_GRID)
    assert [p.context_length for p in curve] == list(DEFAULT_CONTEXT_GRID)

    # Exact formula: 2 * L(28) * n_kv(8) * d_head(128) * S * 1 byte / GiB
    for pt in curve:
        expected_kv_gb = (2 * 28 * 8 * 128 * pt.context_length * 1.0) / BYTES_PER_GIB
        assert math.isclose(pt.kv_cache_gb, expected_kv_gb, rel_tol=1e-9)

    # Doubling context strictly doubles KV cache
    assert math.isclose(curve[1].kv_cache_gb, 2.0 * curve[0].kv_cache_gb, rel_tol=1e-9)
    assert math.isclose(curve[-1].kv_cache_gb, 32.0 * curve[0].kv_cache_gb, rel_tol=1e-9)


def test_rank_adaptive_svd_vocab_compression_reduces_memory_and_boosts_decode():
    model = get_model_preset("qwen3-8b")  # Untied 2x 151,936 x 4096 vocab!
    hw = get_hardware_preset("rtx-3080-10gb")

    full_recipe = CompressionRecipe(name="W4A16+KV8", weight_bits=4, activation_bits=16, kv_bits=8, vocab_bits=8)
    rep_full = analyze(model, hw, full_recipe, context_length=8192)

    prev_vocab_gb = rep_full.memory.vocab_weights_gb
    for rank in (128, 64, 32, 16):
        svd_recipe = CompressionRecipe(
            name=f"W4A16+KV8+SVD-r{rank}",
            weight_bits=4,
            activation_bits=16,
            kv_bits=8,
            vocab_bits=8,
            vocab_svd_rank=rank,
        )
        rep = analyze(model, hw, svd_recipe, context_length=8192)
        assert rep.memory.vocab_weights_gb < prev_vocab_gb
        expected_ratio = (model.vocab_size * model.hidden_size) / (rank * (model.vocab_size + model.hidden_size))
        assert math.isclose(rep.memory.vocab_svd_compression_ratio, expected_ratio, rel_tol=1e-6)
        assert rep.decode.throughput_tok_s > rep_full.decode.throughput_tok_s
        prev_vocab_gb = rep.memory.vocab_weights_gb


def test_roofline_invariants_and_bottleneck_regimes():
    model = get_model_preset("llama-3.2-3b")
    hw = get_hardware_preset("apple-m4-24gb")
    recipe = CompressionRecipe(name="W4A16+KV8", weight_bits=4, activation_bits=16, kv_bits=8, vocab_bits=8)

    report = analyze(model, hw, recipe, context_length=8192, prefill_length=2048, batch_size=1)

    expected_ridge = (hw.peak_fp16_tflops * 1000.0) / hw.memory_bandwidth_gbps
    assert math.isclose(report.decode.ridge_point, expected_ridge, rel_tol=1e-9)
    assert math.isclose(report.prefill.ridge_point, expected_ridge, rel_tol=1e-9)

    # Batch-1 decode is deeply memory-bandwidth-bound; 2048-token prefill is compute-bound
    assert report.decode.bottleneck == "memory-bound"
    assert report.decode.arithmetic_intensity < report.decode.ridge_point
    assert report.prefill.bottleneck == "compute-bound"
    assert report.prefill.arithmetic_intensity >= report.prefill.ridge_point

    # Attainable performance matches min(C_peak, BW * AI)
    for phase in (report.decode, report.prefill):
        expected_tops = min(phase.peak_tops, (hw.memory_bandwidth_gbps * phase.arithmetic_intensity) / 1000.0)
        assert math.isclose(phase.attainable_tops, expected_tops, rel_tol=1e-9)


def test_oom_boundary_and_max_context_closed_form():
    model = get_model_preset("qwen3-8b")
    hw = get_hardware_preset("rtx-3080-10gb")  # 9.0 GB usable
    recipe = CompressionRecipe(name="W4A16+KV8", weight_bits=4, activation_bits=16, kv_bits=8, vocab_bits=8)

    base = analyze(model, hw, recipe, context_length=8192, prefill_length=512)
    max_ctx = base.max_context_before_oom
    assert max_ctx > 8192

    # At max_ctx with fixed prefill chunk (512), memory fits; at max_ctx + 1 it OOMs
    at_limit = analyze(model, hw, recipe, context_length=max_ctx, prefill_length=512)
    over_limit = analyze(model, hw, recipe, context_length=max_ctx + 1, prefill_length=512)
    assert at_limit.oom_status != "OOM"
    assert over_limit.oom_status == "OOM"


def test_asr_rtf_populated_only_for_speech_models():
    hw = get_hardware_preset("iphone-15-pro-max")
    recipe = CompressionRecipe(name="W4A8+KV8", weight_bits=4, activation_bits=8, kv_bits=8, vocab_bits=8)

    whisper_rep = analyze(get_model_preset("whisper-large-v3-turbo"), hw, recipe, context_length=448)
    qwen_asr_rep = analyze(get_model_preset("qwen3-asr-0.6b"), hw, recipe, context_length=4096)
    llm_rep = analyze(get_model_preset("qwen3-1.7b"), hw, recipe, context_length=4096)

    assert whisper_rep.rtf is not None and 0.0 < whisper_rep.rtf < 1.0
    assert whisper_rep.audio_encoder_ms is not None and whisper_rep.audio_encoder_ms > 0
    assert qwen_asr_rep.rtf is not None and 0.0 < qwen_asr_rep.rtf < 1.0
    assert llm_rep.rtf is None
    assert llm_rep.audio_encoder_ms is None
