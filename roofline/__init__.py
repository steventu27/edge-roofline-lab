"""Clean-room analytical Roofline, KV-Cache, and quantization memory-wall engine."""

from roofline.engine import (
    DEFAULT_CONTEXT_GRID,
    analyze,
    context_scaling_curve,
    count_backbone_params,
    count_frontend_params,
    count_vocab_params,
    estimate_quality_proxy,
)
from roofline.hf_parser import fetch_hf_config, parse_hf_config, parse_hf_config_json
from roofline.pareto import extract_pareto_frontier, recommend_recipes
from roofline.presets import (
    build_recipe_matrix,
    default_compression_recipes,
    get_hardware_preset,
    get_model_preset,
    load_hardware_presets,
    load_model_presets,
)
from roofline.schemas import (
    AnalysisReport,
    CompressionRecipe,
    ContextPoint,
    FrontendSpec,
    HardwareProfile,
    MemoryBreakdown,
    ModelSpec,
    ParetoSummary,
    RooflinePhaseResult,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DEFAULT_CONTEXT_GRID",
    "AnalysisReport",
    "CompressionRecipe",
    "ContextPoint",
    "FrontendSpec",
    "HardwareProfile",
    "MemoryBreakdown",
    "ModelSpec",
    "ParetoSummary",
    "RooflinePhaseResult",
    "analyze",
    "build_recipe_matrix",
    "context_scaling_curve",
    "count_backbone_params",
    "count_frontend_params",
    "count_vocab_params",
    "default_compression_recipes",
    "estimate_quality_proxy",
    "extract_pareto_frontier",
    "fetch_hf_config",
    "get_hardware_preset",
    "get_model_preset",
    "load_hardware_presets",
    "load_model_presets",
    "parse_hf_config",
    "parse_hf_config_json",
    "recommend_recipes",
]
