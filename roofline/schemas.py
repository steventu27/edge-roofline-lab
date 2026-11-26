"""Data models for clean-room Roofline, KV-Cache, and compression analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Modality = Literal["llm", "vlm", "asr_enc_dec", "asr_llm"]
OOMStatus = Literal["OK", "TIGHT", "OOM"]
BottleneckType = Literal["memory-bound", "compute-bound"]


@dataclass(frozen=True)
class FrontendSpec:
    """Multimodal encoder frontend (Vision ViT or Audio Conformer/Whisper encoder)."""

    kind: Literal["vision", "audio"]
    num_layers: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    gated_mlp: bool = False
    extra_params: int = 0
    default_tokens: int = 256  # Vision patches or audio frames per 30s chunk

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    """Normalized architectural parameters derived from a Hugging Face config.json."""

    model_id: str
    name: str
    modality: Modality
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool = True
    gated_mlp: bool = True
    has_cross_attention: bool = False
    max_position_embeddings: int = 32768
    hf_repo: str = ""
    frontend: FrontendSpec | None = None
    audio_chunk_seconds: float = 30.0
    speech_tokens_per_sec: float = 3.0
    attention_type: str = field(init=False)

    def __post_init__(self) -> None:
        if self.num_key_value_heads == 1:
            attn = "MQA"
        elif self.num_key_value_heads < self.num_attention_heads:
            attn = f"GQA ({self.num_attention_heads}:{self.num_key_value_heads})"
        else:
            attn = f"MHA ({self.num_attention_heads})"
        object.__setattr__(self, "attention_type", attn)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareProfile:
    """Published hardware accelerator specifications."""

    profile_id: str
    name: str
    category: str
    memory_type: str
    total_memory_gb: float
    usable_memory_ratio: float
    memory_bandwidth_gbps: float
    peak_fp16_tflops: float
    peak_int8_tops: float
    peak_int4_tops: float = 0.0
    notes: str = ""

    @property
    def usable_memory_gb(self) -> float:
        return self.total_memory_gb * self.usable_memory_ratio

    def effective_compute_tops(
        self, weight_bits: float, activation_bits: int
    ) -> tuple[float, str]:
        """Select the applicable compute roof (TOP/s or TFLOP/s) for a precision scheme."""
        if activation_bits >= 16:
            return (self.peak_fp16_tflops, "FP16")
        if activation_bits <= 4 and weight_bits <= 4 and self.peak_int4_tops > 0:
            return (self.peak_int4_tops, "INT4")
        if activation_bits <= 8 and self.peak_int8_tops > 0:
            label = "INT8 (W4A8)" if weight_bits <= 4 else "INT8"
            return (self.peak_int8_tops, label)
        return (self.peak_fp16_tflops, "FP16")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["usable_memory_gb"] = round(self.usable_memory_gb, 3)
        return data


@dataclass(frozen=True)
class CompressionRecipe:
    """Quantization + Rank-Adaptive SVD vocabulary/codebook compression recipe."""

    name: str
    weight_bits: float = 16.0
    activation_bits: int = 16
    kv_bits: float = 16.0
    vocab_bits: float | None = None
    vocab_svd_rank: int | None = None
    group_size: int = 128

    @property
    def resolved_vocab_bits(self) -> float:
        return self.vocab_bits if self.vocab_bits is not None else self.weight_bits

    def effective_bits(self, raw_bits: float) -> float:
        """Account for group-wise quantization scale/zero-point overhead for <=4-bit."""
        if raw_bits <= 4.0 and self.group_size > 0:
            # FP16 scale + FP16 zero-point per group => 32 bits / group_size
            return raw_bits + (32.0 / self.group_size)
        return raw_bits

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["resolved_vocab_bits"] = self.resolved_vocab_bits
        data["effective_weight_bits"] = self.effective_bits(self.weight_bits)
        data["effective_kv_bits"] = self.effective_bits(self.kv_bits)
        data["effective_vocab_bits"] = self.effective_bits(self.resolved_vocab_bits)
        return data


@dataclass(frozen=True)
class MemoryBreakdown:
    """Exact analytical breakdown of parameters and memory footprint (GiB-aligned GB)."""

    backbone_params: int
    vocab_params_original: int
    vocab_params_effective: int
    frontend_params: int
    total_params_original: int
    total_params_effective: int
    backbone_weights_gb: float
    vocab_weights_gb: float
    frontend_weights_gb: float
    kv_cache_self_gb: float
    kv_cache_cross_gb: float
    kv_cache_total_gb: float
    activation_overhead_gb: float
    total_memory_gb: float
    vocab_share_of_weights_pct: float
    vocab_share_of_total_pct: float
    kv_share_of_total_pct: float
    vocab_svd_compression_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RooflinePhaseResult:
    """Roofline analytical metrics for either prefill or decode."""

    phase: Literal["prefill", "decode"]
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    ridge_point: float
    peak_tops: float
    precision_label: str
    attainable_tops: float
    bottleneck: BottleneckType
    latency_ms: float
    throughput_tok_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalysisReport:
    """Full Roofline + memory-wall + OOM diagnostic report for one configuration."""

    model: ModelSpec
    hardware: HardwareProfile
    recipe: CompressionRecipe
    context_length: int
    prefill_length: int
    batch_size: int
    memory_budget_gb: float
    memory: MemoryBreakdown
    prefill: RooflinePhaseResult
    decode: RooflinePhaseResult
    utilization_pct: float
    oom_status: OOMStatus
    oom_margin_gb: float
    max_context_before_oom: int
    rtf: float | None = None
    audio_encoder_ms: float | None = None
    quality_proxy_score: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "hardware": self.hardware.to_dict(),
            "recipe": self.recipe.to_dict(),
            "context_length": self.context_length,
            "prefill_length": self.prefill_length,
            "batch_size": self.batch_size,
            "memory_budget_gb": self.memory_budget_gb,
            "memory": self.memory.to_dict(),
            "prefill": self.prefill.to_dict(),
            "decode": self.decode.to_dict(),
            "utilization_pct": self.utilization_pct,
            "oom_status": self.oom_status,
            "oom_margin_gb": self.oom_margin_gb,
            "max_context_before_oom": self.max_context_before_oom,
            "rtf": self.rtf,
            "audio_encoder_ms": self.audio_encoder_ms,
            "quality_proxy_score": self.quality_proxy_score,
        }


@dataclass(frozen=True)
class ContextPoint:
    """Single point on a context-length scaling curve (2K..64K)."""

    context_length: int
    kv_cache_gb: float
    total_memory_gb: float
    decode_tok_s: float
    decode_ai: float
    oom_status: OOMStatus
    rtf: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoSummary:
    """Pareto frontier and budget-aware recipe recommendations."""

    memory_budget_gb: float
    all_candidates: list[AnalysisReport]
    feasible_candidates: list[AnalysisReport]
    pareto_frontier: list[AnalysisReport]
    recommended: AnalysisReport | None
    fastest_in_budget: AnalysisReport | None
    smallest_in_budget: AnalysisReport | None
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_budget_gb": self.memory_budget_gb,
            "all_count": len(self.all_candidates),
            "feasible_count": len(self.feasible_candidates),
            "pareto_frontier": [r.to_dict() for r in self.pareto_frontier],
            "recommended": self.recommended.to_dict() if self.recommended else None,
            "fastest_in_budget": (
                self.fastest_in_budget.to_dict() if self.fastest_in_budget else None
            ),
            "smallest_in_budget": (
                self.smallest_in_budget.to_dict() if self.smallest_in_budget else None
            ),
            "warning": self.warning,
        }
