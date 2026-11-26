"""Zero-dependency CLI for edge-roofline-lab (`python -m roofline`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from roofline.engine import DEFAULT_CONTEXT_GRID, analyze, context_scaling_curve
from roofline.hf_parser import fetch_hf_config, parse_hf_config_json
from roofline.pareto import recommend_recipes
from roofline.presets import (
    get_hardware_preset,
    get_model_preset,
    load_hardware_presets,
    load_model_presets,
)
from roofline.schemas import CompressionRecipe, HardwareProfile, ModelSpec


def _resolve_model(args: argparse.Namespace) -> ModelSpec:
    if args.hf_config:
        raw = Path(args.hf_config).read_text(encoding="utf-8")
        return parse_hf_config_json(raw, name=Path(args.hf_config).stem)
    if args.hf_repo:
        return fetch_hf_config(args.hf_repo)
    return get_model_preset(args.model)


def _resolve_hardware(args: argparse.Namespace) -> HardwareProfile:
    hw = get_hardware_preset(args.hardware)
    if args.npu_tops is not None or args.bw_gbps is not None or args.ram_gb is not None:
        return HardwareProfile(
            profile_id="custom-npu",
            name="Custom Edge Accelerator",
            category="Custom NPU / Accelerator",
            memory_type=hw.memory_type,
            total_memory_gb=args.ram_gb if args.ram_gb is not None else hw.total_memory_gb,
            usable_memory_ratio=hw.usable_memory_ratio,
            memory_bandwidth_gbps=args.bw_gbps if args.bw_gbps is not None else hw.memory_bandwidth_gbps,
            peak_fp16_tflops=(args.npu_tops * 0.5) if args.npu_tops is not None else hw.peak_fp16_tflops,
            peak_int8_tops=args.npu_tops if args.npu_tops is not None else hw.peak_int8_tops,
            peak_int4_tops=(args.npu_tops * 2.0) if args.npu_tops is not None else hw.peak_int4_tops,
        )
    return hw


def _build_recipe(args: argparse.Namespace) -> CompressionRecipe:
    svd_rank = args.svd_rank if args.svd_rank and args.svd_rank > 0 else None
    vocab_bits = args.vocab_bits if args.vocab_bits is not None else args.weight_bits
    label = f"W{int(args.weight_bits)}A{args.act_bits} + KV{int(args.kv_bits)}"
    if svd_rank:
        label += f" + SVD-r{svd_rank}"
    return CompressionRecipe(
        name=label,
        weight_bits=args.weight_bits,
        activation_bits=args.act_bits,
        kv_bits=args.kv_bits,
        vocab_bits=vocab_bits,
        vocab_svd_rank=svd_rank,
    )


def _cmd_list(_args: argparse.Namespace) -> int:
    print("Model Presets:")
    for mid, m in load_model_presets().items():
        print(f"  - {mid:24s} | {m.name:24s} | {m.modality:11s} | {m.attention_type}")
    print("\nHardware Presets:")
    for hid, h in load_hardware_presets().items():
        print(
            f"  - {hid:28s} | {h.total_memory_gb:5.1f} GB ({h.usable_memory_gb:4.1f} GB usable) | "
            f"{h.memory_bandwidth_gbps:6.1f} GB/s | {h.peak_fp16_tflops:5.1f} FP16 TFLOPS / {h.peak_int8_tops:5.1f} INT8 TOPS"
        )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    model = _resolve_model(args)
    hardware = _resolve_hardware(args)
    recipe = _build_recipe(args)
    report = analyze(
        model,
        hardware,
        recipe,
        context_length=args.context,
        prefill_length=args.prefill,
        batch_size=args.batch_size,
        memory_budget_gb=args.budget_gb,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    m = report.memory
    print(f"Model:    {model.name} ({model.modality}, {model.attention_type}, {m.total_params_original / 1e9:.2f}B orig -> {m.total_params_effective / 1e9:.2f}B eff)")
    print(f"Hardware: {hardware.name} ({hardware.memory_bandwidth_gbps:.1f} GB/s, usable {report.memory_budget_gb:.2f} GB)")
    print(f"Recipe:   {recipe.name} | Context: {report.context_length:,} | Batch: {report.batch_size}")
    print("-" * 72)
    print(
        f"Memory:   {m.total_memory_gb:.2f} / {report.memory_budget_gb:.2f} GB "
        f"({report.utilization_pct:.1f}%) [{report.oom_status}] | Max ctx before OOM: {report.max_context_before_oom:,}"
    )
    print(
        f"  Backbone: {m.backbone_weights_gb:.2f} GB | Vocab: {m.vocab_weights_gb:.2f} GB "
        f"({m.vocab_share_of_total_pct:.1f}% total, SVD {m.vocab_svd_compression_ratio:.1f}x) | "
        f"Frontend: {m.frontend_weights_gb:.2f} GB"
    )
    print(
        f"  KV-Cache: {m.kv_cache_total_gb:.2f} GB ({m.kv_share_of_total_pct:.1f}% total) | "
        f"Activations/Runtime: {m.activation_overhead_gb:.2f} GB"
    )
    print(
        f"Prefill:  {report.prefill.throughput_tok_s:,.1f} tok/s | TTFT {report.prefill.latency_ms:.1f} ms | "
        f"AI {report.prefill.arithmetic_intensity:.1f} vs Ridge {report.prefill.ridge_point:.1f} ({report.prefill.bottleneck})"
    )
    print(
        f"Decode:   {report.decode.throughput_tok_s:,.1f} tok/s | {report.decode.latency_ms:.2f} ms/tok | "
        f"AI {report.decode.arithmetic_intensity:.2f} vs Ridge {report.decode.ridge_point:.1f} ({report.decode.bottleneck})"
    )
    if report.rtf is not None:
        print(
            f"ASR RTF:  {report.rtf:.4f}x ({1.0 / report.rtf:.1f}x real-time) | "
            f"30s Audio Encoder: {report.audio_encoder_ms:.1f} ms"
        )
    return 0


def _cmd_pareto(args: argparse.Namespace) -> int:
    model = _resolve_model(args)
    hardware = _resolve_hardware(args)
    summary = recommend_recipes(
        model,
        hardware,
        context_length=args.context,
        batch_size=args.batch_size,
        memory_budget_gb=args.budget_gb,
    )
    if args.json:
        print(json.dumps(summary.to_dict(), indent=2))
        return 0

    print(f"Pareto Recipe Sweep: {model.name} on {hardware.name} @ {args.context:,} ctx (Budget: {summary.memory_budget_gb:.2f} GB)")
    if summary.warning:
        print(f"WARNING: {summary.warning}")
    if summary.recommended:
        rec = summary.recommended
        print(
            f"Recommended: {rec.recipe.name} -> {rec.memory.total_memory_gb:.2f} GB, "
            f"{rec.decode.throughput_tok_s:.1f} tok/s, Quality proxy {rec.quality_proxy_score:.1f}"
        )
    print("\nPareto Frontier:")
    print(f"{'Recipe':30s} {'Total GB':>9s} {'Vocab GB':>9s} {'KV GB':>8s} {'Decode tok/s':>13s} {'Quality':>8s} {'Status':>7s}")
    for r in summary.pareto_frontier:
        print(
            f"{r.recipe.name:30s} {r.memory.total_memory_gb:9.2f} {r.memory.vocab_weights_gb:9.2f} "
            f"{r.memory.kv_cache_total_gb:8.2f} {r.decode.throughput_tok_s:13.1f} "
            f"{r.quality_proxy_score:8.1f} {r.oom_status:>7s}"
        )
    return 0


def _cmd_curve(args: argparse.Namespace) -> int:
    model = _resolve_model(args)
    hardware = _resolve_hardware(args)
    recipe = _build_recipe(args)
    pts = context_scaling_curve(
        model,
        hardware,
        recipe,
        context_lengths=DEFAULT_CONTEXT_GRID,
        batch_size=args.batch_size,
        memory_budget_gb=args.budget_gb,
    )
    if args.json:
        print(json.dumps([p.to_dict() for p in pts], indent=2))
        return 0
    print(f"KV-Cache Context Curve: {model.name} on {hardware.name} ({recipe.name})")
    print(f"{'Context':>8s} {'KV GB':>8s} {'Total GB':>9s} {'Decode tok/s':>13s} {'Decode AI':>10s} {'Status':>7s}")
    for p in pts:
        print(
            f"{p.context_length:8,d} {p.kv_cache_gb:8.2f} {p.total_memory_gb:9.2f} "
            f"{p.decode_tok_s:13.1f} {p.decode_ai:10.2f} {p.oom_status:>7s}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roofline",
        description="Clean-room Edge AI Roofline, KV-Cache & Quantization/SVD diagnostics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List built-in model and hardware presets.")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default="qwen3-1.7b", help="Model preset ID.")
        p.add_argument("--hf-config", help="Path to a local Hugging Face config.json file.")
        p.add_argument("--hf-repo", help="Public Hugging Face repo ID to fetch config.json from.")
        p.add_argument("--hardware", default="apple-m4-24gb", help="Hardware preset ID.")
        p.add_argument("--ram-gb", type=float, default=None, help="Override total RAM/VRAM (GB).")
        p.add_argument("--bw-gbps", type=float, default=None, help="Override memory bandwidth (GB/s).")
        p.add_argument("--npu-tops", type=float, default=None, help="Override peak INT8 TOPS.")
        p.add_argument("--budget-gb", type=float, default=None, help="Override usable memory budget (GB).")
        p.add_argument("--context", type=int, default=8192, help="Total context length (tokens).")
        p.add_argument("--batch-size", type=int, default=1, help="Batch size.")
        p.add_argument("--json", action="store_true", help="Output machine-readable JSON.")

    def add_recipe(p: argparse.ArgumentParser) -> None:
        p.add_argument("--weight-bits", type=float, default=4.0, help="Weight bit-width (16, 8, 4).")
        p.add_argument("--act-bits", type=int, default=16, help="Activation bit-width (16, 8).")
        p.add_argument("--kv-bits", type=float, default=8.0, help="KV-cache bit-width (16, 8, 4).")
        p.add_argument("--vocab-bits", type=float, default=None, help="Vocab/embedding bit-width.")
        p.add_argument("--svd-rank", type=int, default=0, help="Rank-Adaptive SVD vocab rank (0=off, 16/32/64/128).")

    p_analyze = sub.add_parser("analyze", help="Analyze a single model/hardware/recipe configuration.")
    add_common(p_analyze)
    add_recipe(p_analyze)
    p_analyze.add_argument("--prefill", type=int, default=None, help="Prefill prompt length.")

    p_pareto = sub.add_parser("pareto", help="Sweep quantization + SVD recipes and show Pareto frontier.")
    add_common(p_pareto)

    p_curve = sub.add_parser("curve", help="Show KV-cache and decode speed scaling from 2K to 64K.")
    add_common(p_curve)
    add_recipe(p_curve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "pareto":
        return _cmd_pareto(args)
    if args.command == "curve":
        return _cmd_curve(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
