"""Load public model, hardware, and compression recipe presets."""

from __future__ import annotations

import json
from pathlib import Path

from roofline.hf_parser import parse_hf_config
from roofline.schemas import CompressionRecipe, HardwareProfile, ModelSpec

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PROFILES_DIR = _REPO_ROOT / "profiles"


def load_hardware_presets(path: Path | None = None) -> dict[str, HardwareProfile]:
    """Load public hardware profiles from profiles/hardware_presets.json."""
    target = path or (_PROFILES_DIR / "hardware_presets.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    profiles: dict[str, HardwareProfile] = {}
    for entry in data["profiles"]:
        prof = HardwareProfile(
            profile_id=entry["id"],
            name=entry["name"],
            category=entry["category"],
            memory_type=entry["memory_type"],
            total_memory_gb=float(entry["total_memory_gb"]),
            usable_memory_ratio=float(entry["usable_memory_ratio"]),
            memory_bandwidth_gbps=float(entry["memory_bandwidth_gbps"]),
            peak_fp16_tflops=float(entry["peak_fp16_tflops"]),
            peak_int8_tops=float(entry["peak_int8_tops"]),
            peak_int4_tops=float(entry.get("peak_int4_tops", 0.0)),
            notes=entry.get("notes", ""),
        )
        profiles[prof.profile_id] = prof
    return profiles


def load_model_presets(path: Path | None = None) -> dict[str, ModelSpec]:
    """Load public model architectures from profiles/model_presets.json."""
    target = path or (_PROFILES_DIR / "model_presets.json")
    data = json.loads(target.read_text(encoding="utf-8"))
    models: dict[str, ModelSpec] = {}
    for entry in data["models"]:
        spec = parse_hf_config(
            entry["config"],
            name=entry["name"],
            model_id=entry["id"],
            hf_repo=entry.get("hf_repo", ""),
        )
        models[spec.model_id] = spec
    return models


def get_hardware_preset(profile_id: str) -> HardwareProfile:
    presets = load_hardware_presets()
    if profile_id not in presets:
        raise KeyError(f"Unknown hardware profile '{profile_id}'. Available: {', '.join(presets)}")
    return presets[profile_id]


def get_model_preset(model_id: str) -> ModelSpec:
    presets = load_model_presets()
    if model_id not in presets:
        raise KeyError(f"Unknown model preset '{model_id}'. Available: {', '.join(presets)}")
    return presets[model_id]


def default_compression_recipes() -> list[CompressionRecipe]:
    """Standard edge quantization and KV-cache baselines (without SVD)."""
    return [
        CompressionRecipe(
            name="FP16 + KV16",
            weight_bits=16.0,
            activation_bits=16,
            kv_bits=16.0,
            vocab_bits=16.0,
            vocab_svd_rank=None,
        ),
        CompressionRecipe(
            name="W8A16 + KV16",
            weight_bits=8.0,
            activation_bits=16,
            kv_bits=16.0,
            vocab_bits=8.0,
            vocab_svd_rank=None,
        ),
        CompressionRecipe(
            name="W8A16 + KV8",
            weight_bits=8.0,
            activation_bits=16,
            kv_bits=8.0,
            vocab_bits=8.0,
            vocab_svd_rank=None,
        ),
        CompressionRecipe(
            name="W4A16 + KV8",
            weight_bits=4.0,
            activation_bits=16,
            kv_bits=8.0,
            vocab_bits=8.0,
            vocab_svd_rank=None,
        ),
        CompressionRecipe(
            name="W4A8 + KV8",
            weight_bits=4.0,
            activation_bits=8,
            kv_bits=8.0,
            vocab_bits=8.0,
            vocab_svd_rank=None,
        ),
        CompressionRecipe(
            name="INT4 + KV4",
            weight_bits=4.0,
            activation_bits=8,
            kv_bits=4.0,
            vocab_bits=4.0,
            vocab_svd_rank=None,
        ),
    ]


def build_recipe_matrix(svd_ranks: tuple[int | None, ...] = (None, 128, 64, 32, 16)) -> list[CompressionRecipe]:
    """Build full Cartesian matrix of quantization baselines x Rank-Adaptive SVD vocab ranks."""
    recipes: list[CompressionRecipe] = []
    for base in default_compression_recipes():
        for rank in svd_ranks:
            if rank is None:
                recipes.append(base)
            else:
                recipes.append(
                    CompressionRecipe(
                        name=f"{base.name} + SVD-r{rank}",
                        weight_bits=base.weight_bits,
                        activation_bits=base.activation_bits,
                        kv_bits=base.kv_bits,
                        vocab_bits=base.vocab_bits,
                        vocab_svd_rank=rank,
                        group_size=base.group_size,
                    )
                )
    return recipes
