"""Unit tests for Pareto frontier extraction and budget-aware recipe recommendation."""

from __future__ import annotations

from roofline.pareto import _dominates, recommend_recipes
from roofline.presets import get_hardware_preset, get_model_preset


def test_pareto_frontier_has_no_dominated_recipes():
    model = get_model_preset("qwen3-8b")
    hw = get_hardware_preset("rtx-3080-10gb")
    summary = recommend_recipes(model, hw, context_length=16384)

    assert summary.recommended is not None
    assert summary.fastest_in_budget is not None
    assert summary.smallest_in_budget is not None
    assert len(summary.pareto_frontier) >= 2

    # Verify non-dominance invariant across every pair in the frontier
    for a in summary.pareto_frontier:
        assert a.oom_status != "OOM"
        for b in summary.pareto_frontier:
            if a is not b:
                assert not _dominates(a, b)


def test_tight_edge_budget_selects_compressed_svd_recipe():
    # Qwen3-8B at 16K context on 8GB M3 (~5.36 GB usable): FP16/W8/uncompressed W4+KV8 OOM;
    # INT4+KV4 or SVD-compressed recipes fit!
    model = get_model_preset("qwen3-8b")
    hw = get_hardware_preset("apple-m3-8gb")
    summary = recommend_recipes(model, hw, context_length=16384)

    assert summary.recommended is not None
    assert summary.recommended.oom_status != "OOM"
    assert summary.recommended.memory.total_memory_gb <= hw.usable_memory_gb
    assert summary.recommended.recipe.weight_bits <= 4.0
    # Uncompressed FP16 must be excluded from feasible set
    assert all(r.recipe.weight_bits < 16.0 for r in summary.feasible_candidates)


def test_impossible_budget_returns_clear_oom_warning():
    model = get_model_preset("qwen3-8b")
    hw = get_hardware_preset("iphone-15-pro-max")
    summary = recommend_recipes(model, hw, context_length=32768, memory_budget_gb=1.0)

    assert summary.recommended is None
    assert summary.feasible_candidates == []
    assert summary.pareto_frontier == []
    assert summary.warning is not None
    assert "OOM" in summary.warning
