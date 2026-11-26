"""Consistency checks across JSON presets, offline web dashboard, and CLI."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from roofline.cli import main as cli_main
from roofline.engine import analyze
from roofline.presets import get_hardware_preset, get_model_preset
from roofline.schemas import CompressionRecipe

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_web_embedded_presets_match_profiles_json():
    hw_json = json.loads((REPO_ROOT / "profiles" / "hardware_presets.json").read_text(encoding="utf-8"))
    model_json = json.loads((REPO_ROOT / "profiles" / "model_presets.json").read_text(encoding="utf-8"))
    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")

    match = re.search(
        r'<script id="embedded-presets" type="application/json">\s*(\{.*?\})\s*</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None, "web/index.html must embed synced JSON presets for offline use."
    embedded = json.loads(match.group(1))

    assert embedded["hardware"] == hw_json["profiles"]
    assert embedded["models"] == model_json["models"]


def test_cli_commands_produce_valid_json(capsys):
    assert cli_main(["list"]) == 0
    list_out = capsys.readouterr().out
    assert "qwen3-1.7b" in list_out
    assert "apple-m4-24gb" in list_out

    assert cli_main([
        "analyze", "--model", "qwen3-asr-0.6b", "--hardware", "jetson-orin-nano-8gb",
        "--context", "4096", "--svd-rank", "64", "--json",
    ]) == 0
    analyze_payload = json.loads(capsys.readouterr().out)
    assert analyze_payload["model"]["model_id"] == "qwen3-asr-0.6b"
    assert analyze_payload["rtf"] is not None

    assert cli_main([
        "pareto", "--model", "qwen2.5-vl-3b", "--hardware", "apple-m4-24gb",
        "--context", "8192", "--json",
    ]) == 0
    pareto_payload = json.loads(capsys.readouterr().out)
    assert pareto_payload["recommended"] is not None

    assert cli_main([
        "curve", "--model", "llama-3.2-3b", "--hardware", "rtx-3080-12gb", "--json",
    ]) == 0
    curve_payload = json.loads(capsys.readouterr().out)
    assert len(curve_payload) == 6


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed for JS parity check")
def test_web_js_engine_matches_python_engine_numerically():
    html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert len(scripts) == 1, "Expected exactly one inline application <script> block in web/index.html"
    js_full = scripts[0]

    # 1. Syntax check full inline JS bundle with node --check
    syntax = subprocess.run(
        ["node", "--check", "--input-type=commonjs"],
        input=js_full,
        text=True,
        capture_output=True,
        check=False,
    )
    assert syntax.returncode == 0, f"JS syntax error: {syntax.stderr}"

    # 2. Extract pure parser + engine functions before DOM wiring and compare against Python
    start_marker = "const BYTES_PER_GIB"
    end_marker = "/* =========================================================================\n   * 3. Application State & DOM Wiring"
    start_idx = js_full.index(start_marker)
    end_idx = js_full.index(end_marker)
    pure_js = js_full[start_idx:end_idx]
    pure_js = re.sub(
        r'const PRESETS = JSON\.parse\(.*?\);',
        "",
        pure_js,
    )

    hw_json = json.loads((REPO_ROOT / "profiles" / "hardware_presets.json").read_text(encoding="utf-8"))
    model_json = json.loads((REPO_ROOT / "profiles" / "model_presets.json").read_text(encoding="utf-8"))

    harness = f"""
{pure_js}
const hwList = {json.dumps(hw_json["profiles"])};
const modelList = {json.dumps(model_json["models"])};
const hw = hwList.find(h => h.id === "apple-m4-24gb");
const out = [];
for (const entry of modelList) {{
  const m = parseHFConfig(entry.config, {{ id: entry.id, name: entry.name, hf_repo: entry.hf_repo }});
  for (const rank of [null, 64]) {{
    const rec = {{ name: "test", weight_bits: 4, activation_bits: 8, kv_bits: 8, vocab_bits: 8, vocab_svd_rank: rank }};
    const r = analyze(m, hw, rec, {{ context_length: 8192, prefill_length: 2048, batch_size: 1 }});
    out.push({{
      model_id: entry.id,
      svd_rank: rank,
      total_params_original: r.memory.total_params_original,
      total_params_effective: r.memory.total_params_effective,
      vocab_weights_gb: r.memory.vocab_weights_gb,
      kv_cache_total_gb: r.memory.kv_cache_total_gb,
      total_memory_gb: r.memory.total_memory_gb,
      decode_tok_s: r.decode.throughput_tok_s,
      decode_ai: r.decode.arithmetic_intensity,
      prefill_tok_s: r.prefill.throughput_tok_s,
      max_context_before_oom: r.max_context_before_oom,
      rtf: r.rtf,
      quality_proxy_score: r.quality_proxy_score
    }});
  }}
}}
process.stdout.write(JSON.stringify(out));
"""
    run = subprocess.run(
        ["node", "-e", harness],
        text=True,
        capture_output=True,
        check=True,
    )
    js_results = json.loads(run.stdout)
    py_hw = get_hardware_preset("apple-m4-24gb")

    for row in js_results:
        py_model = get_model_preset(row["model_id"])
        py_rec = CompressionRecipe(
            name="test",
            weight_bits=4,
            activation_bits=8,
            kv_bits=8,
            vocab_bits=8,
            vocab_svd_rank=row["svd_rank"],
        )
        py_res = analyze(py_model, py_hw, py_rec, context_length=8192, prefill_length=2048, batch_size=1)

        assert row["total_params_original"] == py_res.memory.total_params_original
        assert row["total_params_effective"] == py_res.memory.total_params_effective
        assert row["max_context_before_oom"] == py_res.max_context_before_oom
        assert math.isclose(row["vocab_weights_gb"], py_res.memory.vocab_weights_gb, rel_tol=1e-9)
        assert math.isclose(row["kv_cache_total_gb"], py_res.memory.kv_cache_total_gb, rel_tol=1e-9)
        assert math.isclose(row["total_memory_gb"], py_res.memory.total_memory_gb, rel_tol=1e-9)
        assert math.isclose(row["decode_tok_s"], py_res.decode.throughput_tok_s, rel_tol=1e-9)
        assert math.isclose(row["decode_ai"], py_res.decode.arithmetic_intensity, rel_tol=1e-9)
        assert math.isclose(row["prefill_tok_s"], py_res.prefill.throughput_tok_s, rel_tol=1e-9)
        assert math.isclose(row["quality_proxy_score"], py_res.quality_proxy_score, rel_tol=1e-9)
        if py_res.rtf is None:
            assert row["rtf"] is None
        else:
            assert math.isclose(row["rtf"], py_res.rtf, rel_tol=1e-9)

