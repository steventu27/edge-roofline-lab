"""First-principles Roofline, KV-Cache, and SVD vocabulary compression engine.

Unit conventions:
- Memory footprint and VRAM/UMA capacities are reported in binary GiB (1024^3 bytes),
  labeled "GB" to match standard GPU/OS tooling (nvidia-smi, Activity Monitor).
- Hardware memory bandwidth uses decimal GB/s (10^9 bytes/s) and compute uses
  decimal TFLOPS / TOPS (10^12 ops/s) to match published vendor datasheets.
- Roofline arithmetic intensity (OPs/Byte) and latency calculations operate directly
  on raw bytes and raw operations so dimensions remain strictly consistent.
"""

from __future__ import annotations

import math

from roofline.schemas import (
    AnalysisReport,
    BottleneckType,
    CompressionRecipe,
    ContextPoint,
    HardwareProfile,
    MemoryBreakdown,
    ModelSpec,
    OOMStatus,
    RooflinePhaseResult,
)

BYTES_PER_GIB = float(1024**3)
DEFAULT_CONTEXT_GRID: tuple[int, ...] = (2048, 4096, 8192, 16384, 32768, 65536)


def count_backbone_params(model: ModelSpec) -> int:
    """Count exact Transformer decoder backbone parameters (excluding vocab & frontend)."""
    d = model.hidden_size
    q_dim = model.num_attention_heads * model.head_dim
    kv_dim = model.num_key_value_heads * model.head_dim

    # Self-attention: W_q, W_k, W_v, W_o
    self_attn = (d * q_dim) + (2 * d * kv_dim) + (q_dim * d)
    # Cross-attention (encoder-decoder models such as Whisper)
    cross_attn = ((d * q_dim) + (2 * d * kv_dim) + (q_dim * d)) if model.has_cross_attention else 0
    # Feed-forward: SwiGLU (gate + up + down = 3 matrices) or standard GELU (up + down = 2)
    mlp = (3 if model.gated_mlp else 2) * d * model.intermediate_size
    # RMSNorm / LayerNorm weights
    norms = (3 if model.has_cross_attention else 2) * d

    per_layer = self_attn + cross_attn + mlp + norms
    return model.num_hidden_layers * per_layer + d  # + final norm


def count_vocab_params(model: ModelSpec, vocab_svd_rank: int | None = None) -> tuple[int, int, int]:
    """Return (original_total, effective_total, effective_per_table) for vocab/codebook weights."""
    tables = 1 if model.tie_word_embeddings else 2
    per_table_orig = model.vocab_size * model.hidden_size
    if vocab_svd_rank is not None and vocab_svd_rank > 0:
        rank = min(vocab_svd_rank, model.hidden_size)
        per_table_eff = min(per_table_orig, rank * (model.vocab_size + model.hidden_size))
    else:
        per_table_eff = per_table_orig
    return (tables * per_table_orig, tables * per_table_eff, per_table_eff)


def count_frontend_params(model: ModelSpec) -> int:
    """Count parameters of optional multimodal encoder frontend (Vision ViT or Audio encoder)."""
    if model.frontend is None:
        return 0
    f = model.frontend
    d = f.hidden_size
    attn = 4 * d * d
    mlp = (3 if f.gated_mlp else 2) * d * f.intermediate_size
    norms = 2 * d
    return f.num_layers * (attn + mlp + norms) + f.extra_params + d


def estimate_quality_proxy(model: ModelSpec, recipe: CompressionRecipe) -> float:
    """Analytical quality-retention proxy (0-100) for Pareto recipe comparison.

    NOTE: This is a clean-room analytical heuristic reflecting bit-width and low-rank
    truncation trade-offs, not an empirical benchmark accuracy measurement.
    """
    score = 100.0

    # Weight quantization penalty
    if recipe.weight_bits < 16.0:
        if recipe.weight_bits >= 8.0:
            score -= 0.5 * (16.0 - recipe.weight_bits) / 8.0
        elif recipe.weight_bits >= 4.0:
            score -= 0.5 + 2.3 * (8.0 - recipe.weight_bits) / 4.0
        else:
            score -= 2.8 + 5.0 * (4.0 - recipe.weight_bits)

    # Activation quantization penalty
    if recipe.activation_bits <= 4:
        score -= 3.5
    elif recipe.activation_bits <= 8:
        score -= 0.7

    # KV-cache quantization penalty
    if recipe.kv_bits < 16.0:
        if recipe.kv_bits >= 8.0:
            score -= 0.4 * (16.0 - recipe.kv_bits) / 8.0
        elif recipe.kv_bits >= 4.0:
            score -= 0.4 + 1.5 * (8.0 - recipe.kv_bits) / 4.0
        else:
            score -= 1.9 + 3.0 * (4.0 - recipe.kv_bits)

    # Low-bit embedding/vocab quantization penalty (vocab tables are sensitive below 8-bit)
    if recipe.resolved_vocab_bits < 8.0:
        score -= 1.2 * (8.0 - recipe.resolved_vocab_bits) / 4.0

    # Rank-Adaptive SVD truncation penalty (smooth spectral decay proxy)
    if recipe.vocab_svd_rank is not None and recipe.vocab_svd_rank > 0:
        r = min(recipe.vocab_svd_rank, model.hidden_size)
        ref_dim = min(model.hidden_size, 512)
        score -= 12.0 * math.exp(-0.022 * r) + 1.2 * max(0.0, 1.0 - r / ref_dim)

    return round(max(40.0, min(100.0, score)), 2)


def compute_memory_breakdown(
    model: ModelSpec,
    recipe: CompressionRecipe,
    *,
    context_length: int,
    prefill_length: int,
    batch_size: int = 1,
) -> tuple[MemoryBreakdown, float, float, float]:
    """Compute detailed memory breakdown and return raw active weight & KV byte sizes.

    Returns:
        (MemoryBreakdown, active_decoder_weight_bytes, frontend_weight_bytes, kv_total_bytes)
    """
    backbone_params = count_backbone_params(model)
    vocab_orig, vocab_eff, vocab_per_table_eff = count_vocab_params(model, recipe.vocab_svd_rank)
    frontend_params = count_frontend_params(model)

    w_bytes_per_param = recipe.effective_bits(recipe.weight_bits) / 8.0
    v_bytes_per_param = recipe.effective_bits(recipe.resolved_vocab_bits) / 8.0
    kv_bytes_per_elem = recipe.effective_bits(recipe.kv_bits) / 8.0

    backbone_bytes = backbone_params * w_bytes_per_param
    vocab_bytes = vocab_eff * v_bytes_per_param
    frontend_bytes = frontend_params * w_bytes_per_param

    # Active weights streamed per decode step: backbone + 1 LM-head matrix (input embed is lookup)
    lm_head_bytes = vocab_per_table_eff * v_bytes_per_param
    active_decoder_weight_bytes = backbone_bytes + lm_head_bytes

    # Self-attention KV-Cache (GQA / MHA / MQA): 2 (K,V) * L * n_kv * d_head * S * B
    kv_self_bytes = (
        2.0
        * model.num_hidden_layers
        * model.num_key_value_heads
        * model.head_dim
        * context_length
        * batch_size
        * kv_bytes_per_elem
    )

    # Encoder-decoder cross-attention KV-Cache (e.g. Whisper 1500 audio frames)
    if model.has_cross_attention and model.frontend is not None:
        kv_cross_bytes = (
            2.0
            * model.num_hidden_layers
            * model.num_key_value_heads
            * model.head_dim
            * model.frontend.default_tokens
            * batch_size
            * kv_bytes_per_elem
        )
    else:
        kv_cross_bytes = 0.0

    kv_total_bytes = kv_self_bytes + kv_cross_bytes

    # Working activation + tiled-attention buffer + FP32 output logits + runtime allocator headroom
    total_weight_bytes = backbone_bytes + vocab_bytes + frontend_bytes
    chunk_tokens = min(max(1, prefill_length), 512)
    act_elem_bytes = max(1.0, recipe.activation_bits / 8.0)
    layer_act_bytes = (
        batch_size * chunk_tokens * (4 * model.hidden_size + model.intermediate_size) * act_elem_bytes
    )
    logits_bytes = batch_size * model.vocab_size * 4.0
    runtime_overhead_bytes = max(64.0 * (1024**2), 0.04 * total_weight_bytes)
    activation_overhead_bytes = layer_act_bytes + logits_bytes + runtime_overhead_bytes

    total_bytes = total_weight_bytes + kv_total_bytes + activation_overhead_bytes

    vocab_share_weights = (vocab_bytes / total_weight_bytes * 100.0) if total_weight_bytes > 0 else 0.0
    vocab_share_total = (vocab_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
    kv_share_total = (kv_total_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
    svd_ratio = (vocab_orig / vocab_eff) if vocab_eff > 0 else 1.0

    breakdown = MemoryBreakdown(
        backbone_params=backbone_params,
        vocab_params_original=vocab_orig,
        vocab_params_effective=vocab_eff,
        frontend_params=frontend_params,
        total_params_original=backbone_params + vocab_orig + frontend_params,
        total_params_effective=backbone_params + vocab_eff + frontend_params,
        backbone_weights_gb=backbone_bytes / BYTES_PER_GIB,
        vocab_weights_gb=vocab_bytes / BYTES_PER_GIB,
        frontend_weights_gb=frontend_bytes / BYTES_PER_GIB,
        kv_cache_self_gb=kv_self_bytes / BYTES_PER_GIB,
        kv_cache_cross_gb=kv_cross_bytes / BYTES_PER_GIB,
        kv_cache_total_gb=kv_total_bytes / BYTES_PER_GIB,
        activation_overhead_gb=activation_overhead_bytes / BYTES_PER_GIB,
        total_memory_gb=total_bytes / BYTES_PER_GIB,
        vocab_share_of_weights_pct=vocab_share_weights,
        vocab_share_of_total_pct=vocab_share_total,
        kv_share_of_total_pct=kv_share_total,
        vocab_svd_compression_ratio=svd_ratio,
    )
    return (breakdown, active_decoder_weight_bytes, frontend_bytes, kv_total_bytes)


def _compute_frontend_flops(model: ModelSpec, batch_size: int) -> float:
    if model.frontend is None:
        return 0.0
    f = model.frontend
    tokens = f.default_tokens
    params = count_frontend_params(model)
    # 2 * params per token + full bidirectional self-attention 4 * L * d * S^2
    linear_flops = 2.0 * params * tokens * batch_size
    attn_flops = 4.0 * f.num_layers * f.hidden_size * (tokens**2) * batch_size
    return linear_flops + attn_flops


def _evaluate_roofline_phase(
    phase: str,
    *,
    flops: float,
    bytes_moved: float,
    tokens_processed: float,
    hardware: HardwareProfile,
    recipe: CompressionRecipe,
    bw_efficiency: float,
    compute_efficiency: float,
) -> RooflinePhaseResult:
    peak_tops_raw, precision_label = hardware.effective_compute_tops(
        recipe.weight_bits, recipe.activation_bits
    )
    peak_tops = peak_tops_raw * compute_efficiency
    bw_gbps = hardware.memory_bandwidth_gbps * bw_efficiency

    c_ops = peak_tops * 1e12
    bw_bps = bw_gbps * 1e9
    ridge_point = (peak_tops * 1000.0) / bw_gbps if bw_gbps > 0 else float("inf")

    ai = flops / bytes_moved if bytes_moved > 0 else 0.0
    attainable_ops = min(c_ops, bw_bps * ai)
    attainable_tops = attainable_ops / 1e12
    bottleneck: BottleneckType = "compute-bound" if ai >= ridge_point else "memory-bound"

    latency_s = max(flops / c_ops, bytes_moved / bw_bps) if (c_ops > 0 and bw_bps > 0) else float("inf")
    latency_ms = latency_s * 1000.0
    throughput = tokens_processed / latency_s if latency_s > 0 else 0.0

    return RooflinePhaseResult(
        phase="prefill" if phase == "prefill" else "decode",
        flops=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=ai,
        ridge_point=ridge_point,
        peak_tops=peak_tops,
        precision_label=precision_label,
        attainable_tops=attainable_tops,
        bottleneck=bottleneck,
        latency_ms=latency_ms,
        throughput_tok_s=throughput,
    )


def analyze(
    model: ModelSpec,
    hardware: HardwareProfile,
    recipe: CompressionRecipe,
    *,
    context_length: int = 8192,
    prefill_length: int | None = None,
    batch_size: int = 1,
    memory_budget_gb: float | None = None,
    bw_efficiency: float = 1.0,
    compute_efficiency: float = 1.0,
) -> AnalysisReport:
    """Run full Roofline, VRAM/KV-Cache, OOM, and RTF analytical diagnostics."""
    if context_length <= 0:
        raise ValueError("context_length must be a positive integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not (0.0 < bw_efficiency <= 1.0) or not (0.0 < compute_efficiency <= 1.0):
        raise ValueError("Efficiency factors must be in (0, 1].")

    resolved_prefill = prefill_length if prefill_length is not None else min(context_length, 2048)
    resolved_prefill = max(1, min(resolved_prefill, context_length))
    budget_gb = memory_budget_gb if memory_budget_gb is not None else hardware.usable_memory_gb

    memory, active_dec_weight_bytes, frontend_bytes, kv_total_bytes = compute_memory_breakdown(
        model,
        recipe,
        context_length=context_length,
        prefill_length=resolved_prefill,
        batch_size=batch_size,
    )

    backbone_params = memory.backbone_params
    _, _, lm_head_params_eff = count_vocab_params(model, recipe.vocab_svd_rank)
    q_dim = model.num_attention_heads * model.head_dim

    # --- Decode Roofline (1 autoregressive token per sequence at context S) ---
    decode_linear_flops = 2.0 * (backbone_params + lm_head_params_eff) * batch_size
    decode_self_attn_flops = 4.0 * model.num_hidden_layers * q_dim * context_length * batch_size
    decode_cross_attn_flops = (
        4.0 * model.num_hidden_layers * q_dim * model.frontend.default_tokens * batch_size
        if (model.has_cross_attention and model.frontend is not None)
        else 0.0
    )
    decode_flops = decode_linear_flops + decode_self_attn_flops + decode_cross_attn_flops
    decode_bytes = active_dec_weight_bytes + kv_total_bytes

    decode_res = _evaluate_roofline_phase(
        "decode",
        flops=decode_flops,
        bytes_moved=decode_bytes,
        tokens_processed=float(batch_size),
        hardware=hardware,
        recipe=recipe,
        bw_efficiency=bw_efficiency,
        compute_efficiency=compute_efficiency,
    )

    # --- Prefill Roofline (S_p prompt tokens + multimodal frontend if applicable) ---
    frontend_flops = _compute_frontend_flops(model, batch_size)
    prefill_linear_flops = (
        2.0 * backbone_params * resolved_prefill * batch_size
        + 2.0 * lm_head_params_eff * batch_size
    )
    # Causal self-attention across S_p tokens: 2 * L * q_dim * S_p^2
    prefill_attn_flops = 2.0 * model.num_hidden_layers * q_dim * (resolved_prefill**2) * batch_size
    prefill_flops = prefill_linear_flops + prefill_attn_flops + frontend_flops

    kv_bytes_per_elem = recipe.effective_bits(recipe.kv_bits) / 8.0
    prefill_kv_write_bytes = (
        2.0
        * model.num_hidden_layers
        * model.num_key_value_heads
        * model.head_dim
        * resolved_prefill
        * batch_size
        * kv_bytes_per_elem
    )
    prefill_bytes = active_dec_weight_bytes + frontend_bytes + prefill_kv_write_bytes

    prefill_res = _evaluate_roofline_phase(
        "prefill",
        flops=prefill_flops,
        bytes_moved=prefill_bytes,
        tokens_processed=float(resolved_prefill * batch_size),
        hardware=hardware,
        recipe=recipe,
        bw_efficiency=bw_efficiency,
        compute_efficiency=compute_efficiency,
    )

    # --- OOM Status & Exact Max Context Length Before OOM ---
    utilization_pct = (memory.total_memory_gb / budget_gb * 100.0) if budget_gb > 0 else float("inf")
    oom_margin_gb = budget_gb - memory.total_memory_gb
    if memory.total_memory_gb > budget_gb:
        oom_status: OOMStatus = "OOM"
    elif utilization_pct >= 80.0:
        oom_status = "TIGHT"
    else:
        oom_status = "OK"

    fixed_gb = (
        memory.backbone_weights_gb
        + memory.vocab_weights_gb
        + memory.frontend_weights_gb
        + memory.kv_cache_cross_gb
        + memory.activation_overhead_gb
    )
    kv_per_token_gb = (
        2.0
        * model.num_hidden_layers
        * model.num_key_value_heads
        * model.head_dim
        * batch_size
        * kv_bytes_per_elem
    ) / BYTES_PER_GIB
    remaining_gb = budget_gb - fixed_gb
    max_context_before_oom = (
        int(remaining_gb / kv_per_token_gb) if (remaining_gb > 0 and kv_per_token_gb > 0) else 0
    )

    # --- ASR Real-Time Factor (RTF) for Speech Models ---
    rtf: float | None = None
    audio_encoder_ms: float | None = None
    if model.modality in ("asr_enc_dec", "asr_llm") and model.frontend is not None:
        enc_res = _evaluate_roofline_phase(
            "prefill",
            flops=frontend_flops,
            bytes_moved=max(frontend_bytes, 1.0),
            tokens_processed=float(model.frontend.default_tokens * batch_size),
            hardware=hardware,
            recipe=recipe,
            bw_efficiency=bw_efficiency,
            compute_efficiency=compute_efficiency,
        )
        audio_encoder_ms = enc_res.latency_ms
        utterance_tokens = model.audio_chunk_seconds * model.speech_tokens_per_sec
        total_asr_s = (audio_encoder_ms / 1000.0) + (
            utterance_tokens / decode_res.throughput_tok_s if decode_res.throughput_tok_s > 0 else 0.0
        )
        rtf = total_asr_s / model.audio_chunk_seconds

    quality_proxy = estimate_quality_proxy(model, recipe)

    return AnalysisReport(
        model=model,
        hardware=hardware,
        recipe=recipe,
        context_length=context_length,
        prefill_length=resolved_prefill,
        batch_size=batch_size,
        memory_budget_gb=budget_gb,
        memory=memory,
        prefill=prefill_res,
        decode=decode_res,
        utilization_pct=utilization_pct,
        oom_status=oom_status,
        oom_margin_gb=oom_margin_gb,
        max_context_before_oom=max_context_before_oom,
        rtf=rtf,
        audio_encoder_ms=audio_encoder_ms,
        quality_proxy_score=quality_proxy,
    )


def context_scaling_curve(
    model: ModelSpec,
    hardware: HardwareProfile,
    recipe: CompressionRecipe,
    *,
    context_lengths: tuple[int, ...] = DEFAULT_CONTEXT_GRID,
    batch_size: int = 1,
    memory_budget_gb: float | None = None,
    bw_efficiency: float = 1.0,
    compute_efficiency: float = 1.0,
) -> list[ContextPoint]:
    """Compute KV-cache growth, decode speed, and OOM transitions across context lengths."""
    points: list[ContextPoint] = []
    for ctx in context_lengths:
        rep = analyze(
            model,
            hardware,
            recipe,
            context_length=ctx,
            prefill_length=min(ctx, 2048),
            batch_size=batch_size,
            memory_budget_gb=memory_budget_gb,
            bw_efficiency=bw_efficiency,
            compute_efficiency=compute_efficiency,
        )
        points.append(
            ContextPoint(
                context_length=ctx,
                kv_cache_gb=rep.memory.kv_cache_total_gb,
                total_memory_gb=rep.memory.total_memory_gb,
                decode_tok_s=rep.decode.throughput_tok_s,
                decode_ai=rep.decode.arithmetic_intensity,
                oom_status=rep.oom_status,
                rtf=rep.rtf,
            )
        )
    return points
