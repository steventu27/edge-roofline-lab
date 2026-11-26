# edge-roofline-lab

> **Disclaimer:** This is a personal project. The views, code, and opinions expressed here are my own and do not represent those of my current or past employers.

Clean-room, zero-GPU-cost **analytical Roofline, VRAM / KV-Cache memory-wall, and quantization/SVD trade-off diagnostics** for on-device LLMs, VLMs, multilingual speech-ASR models, and edge/automotive NPUs.

## Features (v0.1 MVP)

- **Pure-Python Analytical Engine (`roofline/`)** — Zero third-party runtime dependencies (Python 3.10+ stdlib only):
  - Built-in public presets derived from Hugging Face `config.json`: **Qwen3-1.7B**, **Qwen3-8B**, **Llama-3.2-3B**, **Whisper-large-v3-turbo**, **Qwen3-ASR-0.6B**, and **Qwen2.5-VL-3B**.
  - Parse any arbitrary Hugging Face `config.json` (paste JSON offline or fetch directly from Hugging Face Hub).
  - Exact memory separation: **Transformer Backbone** vs. **Vocab/Codebook Embedding Layer** (tied/untied) vs. **Vision/Audio Frontend** vs. **GQA/MHA/Cross-Attention KV-Cache (2K–64K)** vs. **Runtime/Activation Headroom**.
  - First-principles **Prefill / Decode Arithmetic Intensity**, hardware **Ridge Point**, **Roofline throughput ceiling** (`tok/s` and speech **RTF**), and closed-form **OOM / max-context** diagnostics.
  - **Compression & Rank-Adaptive SVD Sweep**: compare `FP16`, `W8A16`, `W4A16`, `W4A8`, `INT4+KV4` crossed with **Rank-Adaptive SVD vocab/codebook factorization (`r = 16 / 32 / 64 / 128`)** and automatically extract the in-budget **Pareto-optimal** recipes.
- **Public Hardware Presets (`profiles/`)**:
  - Apple Silicon UMA (`M4 24GB`, `M3/M2/M1 8GB & 16GB`), `iPhone 15 Pro Max (A17 Pro)`, `NVIDIA RTX 3080 (10GB & 12GB)`, `Jetson Orin Nano (Standard & Super)`, `Generic Automotive Cockpit NPU`, plus live custom NPU TOPS & GB/s sliders.
- **Zero-Backend Offline Interactive Dashboard (`web/index.html`)**:
  - Single-file HTML/CSS/SVG/JS instrument — double-click locally with no server or internet required.
  - Real-time log-log **Roofline diagram**, **memory composition stacked bar** against the OOM ceiling, **2K–64K KV-Cache scaling curve**, and click-to-apply **Pareto recipe table**.
- **Empirical Apple Silicon Validation (`benchmarks/m4_kv_cache/`)**:
  - Reproducible `llama.cpp` Metal benchmark harness and raw CSV measurements (`0 → 32K` context, `f16` vs. `q8_0` vs. `q4_0` KV-cache) documenting the `8K` de-quantization crossover and `2.04×` speedup at `32K` on Apple M4 (24GB).

## Quick Start

### 1. Open the Offline Interactive Dashboard (Zero Setup)

Open [`web/index.html`](web/index.html) directly in your browser (double-click in Finder or run):

```bash
open web/index.html
```

Or serve locally if preferred:

```bash
python3 -m http.server 8000 --directory web
# Then open http://localhost:8000
```

### 2. Run the Python CLI (Zero Dependencies)

```bash
# List built-in model and hardware presets
python3 -m roofline list

# Analyze Qwen3-1.7B on Apple M4 24GB at 16K context with W4A16 + KV8 + SVD-r64
python3 -m roofline analyze \
  --model qwen3-1.7b \
  --hardware apple-m4-24gb \
  --context 16384 \
  --weight-bits 4 --kv-bits 8 --vocab-bits 8 --svd-rank 64

# Sweep quantization + SVD recipes and show the Pareto frontier
python3 -m roofline pareto --model qwen3-8b --hardware rtx-3080-10gb --context 32768

# Inspect KV-Cache growth and decode throughput from 2K to 64K
python3 -m roofline curve --model llama-3.2-3b --hardware apple-m3-8gb --weight-bits 4 --kv-bits 4

# Analyze any custom Hugging Face config.json or custom NPU envelope
python3 -m roofline analyze --hf-config path/to/config.json --npu-tops 80 --bw-gbps 102 --ram-gb 12
```

### 3. Run Unit & Parity Tests

```bash
uv run --with pytest pytest -v
# or with pytest installed in your environment:
pytest -v
```

## Repository Layout

```text
edge-roofline-lab/
├── roofline/       # Pure-Python analytical Roofline, KV-Cache, HF parser & Pareto engine
├── profiles/       # Public hardware & Hugging Face model JSON presets
├── web/            # Self-contained offline HTML/CSS/SVG/JS interactive visualizer
├── benchmarks/     # Empirical on-device validation harnesses & raw CSV measurements
├── tests/          # Pytest unit tests + JS/Python numerical parity tests
└── docs/           # First-principles equations & methodology notes
```

See [`docs/methodology.md`](docs/methodology.md) for full analytical equations and unit conventions.

## License

Released under the [Apache License 2.0](LICENSE).
