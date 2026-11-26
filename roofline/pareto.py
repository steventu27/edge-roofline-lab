"""Multi-recipe compression sweep and Pareto-optimal recipe recommender."""

from __future__ import annotations

from roofline.engine import analyze
from roofline.presets import build_recipe_matrix
from roofline.schemas import (
    AnalysisReport,
    CompressionRecipe,
    HardwareProfile,
    ModelSpec,
    ParetoSummary,
)


def _dominates(a: AnalysisReport, b: AnalysisReport) -> bool:
    """Return True if report `a` Pareto-dominates `b`.

    Objectives:
    - Higher decode throughput (tok/s)
    - Higher analytical quality proxy
    - Lower total memory footprint (GB)
    """
    no_worse = (
        a.decode.throughput_tok_s >= b.decode.throughput_tok_s - 1e-9
        and a.quality_proxy_score >= b.quality_proxy_score - 1e-9
        and a.memory.total_memory_gb <= b.memory.total_memory_gb + 1e-9
    )
    strictly_better = (
        a.decode.throughput_tok_s > b.decode.throughput_tok_s + 1e-9
        or a.quality_proxy_score > b.quality_proxy_score + 1e-9
        or a.memory.total_memory_gb < b.memory.total_memory_gb - 1e-9
    )
    return no_worse and strictly_better


def extract_pareto_frontier(candidates: list[AnalysisReport]) -> list[AnalysisReport]:
    """Return non-dominated Pareto-optimal recipes sorted by quality descending."""
    frontier: list[AnalysisReport] = []
    for cand in candidates:
        dominated = any(
            other is not cand and _dominates(other, cand)
            for other in candidates
        )
        if not dominated:
            frontier.append(cand)
    frontier.sort(
        key=lambda r: (-r.quality_proxy_score, -r.decode.throughput_tok_s, r.memory.total_memory_gb)
    )
    return frontier


def recommend_recipes(
    model: ModelSpec,
    hardware: HardwareProfile,
    *,
    context_length: int = 8192,
    prefill_length: int | None = None,
    batch_size: int = 1,
    memory_budget_gb: float | None = None,
    recipes: list[CompressionRecipe] | None = None,
    bw_efficiency: float = 1.0,
    compute_efficiency: float = 1.0,
) -> ParetoSummary:
    """Evaluate compression + SVD recipes and identify Pareto-optimal fits within budget."""
    budget_gb = memory_budget_gb if memory_budget_gb is not None else hardware.usable_memory_gb
    candidate_recipes = recipes if recipes is not None else build_recipe_matrix()

    all_reports = [
        analyze(
            model,
            hardware,
            recipe,
            context_length=context_length,
            prefill_length=prefill_length,
            batch_size=batch_size,
            memory_budget_gb=budget_gb,
            bw_efficiency=bw_efficiency,
            compute_efficiency=compute_efficiency,
        )
        for recipe in candidate_recipes
    ]

    feasible = [r for r in all_reports if r.oom_status != "OOM"]
    if not feasible:
        smallest_overall = min(all_reports, key=lambda r: r.memory.total_memory_gb)
        warning = (
            f"All {len(all_reports)} recipes OOM at {context_length:,} ctx within {budget_gb:.2f} GB budget. "
            f"Smallest recipe ({smallest_overall.recipe.name}) needs "
            f"{smallest_overall.memory.total_memory_gb:.2f} GB "
            f"(max feasible context: {smallest_overall.max_context_before_oom:,} tokens)."
        )
        return ParetoSummary(
            memory_budget_gb=budget_gb,
            all_candidates=all_reports,
            feasible_candidates=[],
            pareto_frontier=[],
            recommended=None,
            fastest_in_budget=None,
            smallest_in_budget=None,
            warning=warning,
        )

    frontier = extract_pareto_frontier(feasible)
    fastest = max(feasible, key=lambda r: (r.decode.throughput_tok_s, r.quality_proxy_score))
    smallest = min(feasible, key=lambda r: (r.memory.total_memory_gb, -r.quality_proxy_score))

    # Balanced Pareto pick: reward high absolute fidelity, strong throughput, and safe margin
    max_tok_s = max(r.decode.throughput_tok_s for r in frontier)
    min_tok_s = min(r.decode.throughput_tok_s for r in frontier)

    def _utility(rep: AnalysisReport) -> float:
        # Penalize large fidelity losses strongly when higher-fidelity recipes fit comfortably
        quality_term = max(0.0, (rep.quality_proxy_score - 80.0) / 20.0)
        norm_t = (
            (rep.decode.throughput_tok_s - min_tok_s) / (max_tok_s - min_tok_s)
            if max_tok_s > min_tok_s
            else 1.0
        )
        headroom = max(0.0, min(1.0, (budget_gb - rep.memory.total_memory_gb) / budget_gb))
        tight_penalty = 0.14 if rep.oom_status == "TIGHT" else 0.0
        return 0.58 * quality_term + 0.28 * norm_t + 0.14 * headroom - tight_penalty

    recommended = max(frontier, key=_utility)
    warning = (
        f"Tight memory fit ({recommended.utilization_pct:.1f}% of {budget_gb:.2f} GB budget); "
        "consider shorter context or stronger KV/SVD compression."
        if recommended.oom_status == "TIGHT"
        else None
    )

    return ParetoSummary(
        memory_budget_gb=budget_gb,
        all_candidates=all_reports,
        feasible_candidates=feasible,
        pareto_frontier=frontier,
        recommended=recommended,
        fastest_in_budget=fastest,
        smallest_in_budget=smallest,
        warning=warning,
    )
