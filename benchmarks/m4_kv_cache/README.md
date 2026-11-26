# Apple M4 (24 GB) KV-Cache Empirical Benchmark (`Qwen3-1.7B-Q4_K_M`)

Empirical validation of `edge-roofline-lab`'s analytical KV-cache and Roofline models on real Apple Silicon hardware.

## Environment
- **Device:** Apple MacBook Air M4 (24 GB unified LPDDR5X, 120 GB/s peak bandwidth, fanless macOS)
- **Runtime:** Official `ggml-org/llama.cpp` release `b12635` (Metal backend, `-ngl 99`, FlashAttention `-fa 1`)
- **Model:** `unsloth/Qwen3-1.7B-GGUF` (`Qwen3-1.7B-Q4_K_M.gguf`, Apache-2.0, `1,050.43 MiB` mapped buffer; `28` layers, `8` GQA KV heads, `head_dim = 128`)

## Headline Measured Results (`m4_kv_throughput.csv`)

| Context Depth | `f16` Decode (`tg128`) | `q8_0` Decode (`tg128`) | `q4_0` Decode (`tg128`) | `q4_0 / f16` |
| :---: | :---: | :---: | :---: | :---: |
| 0 | **70.85 ± 1.55** | 62.80 ± 7.73 | 56.63 ± 10.59 | 0.80× |
| 1,024 | **65.14 ± 0.47** | 61.38 ± 4.21 | 57.13 ± 10.44 | 0.88× |
| 4,096 | **53.52 ± 1.20** | 51.91 ± 3.34 | 49.54 ± 3.52 | 0.93× |
| 8,192 | 42.13 ± 0.92 | **44.93 ± 2.81** | 43.05 ± 0.46 | 1.02× |
| 16,384 | 26.81 ± 0.40 | 32.91 ± 1.32 | **34.59 ± 5.18** | 1.29× |
| 32,768 | 15.17 ± 0.13 | 22.94 ± 0.73 | **30.90 ± 0.33** | **2.04×** |

## Memory Verification Note
- `llama-bench -v` confirmed `MTL0 KV buffer` matches exact GGML block sizes to `0.00 MiB` (`140.00 / 74.38 / 39.38 MiB` at `n_ctx = 1,280`, scaling to `3.53 / 1.87 / 0.99 GiB` at `n_ctx = 33,024`).
- `m4_kv_memory.csv` also records raw macOS `/usr/bin/time -l` metrics (`MaxRSS` and `peak memory footprint`), which double-count shared Metal GPU buffers across VM and GPU ledgers on Darwin (`2.0×` KV slope). Always cross-check OS RSS against runtime Metal allocator logs.

## Reproduce
```bash
python3 run_m4_kv_bench.py \
  --llama-bench /path/to/llama-bench \
  --model /path/to/Qwen3-1.7B-Q4_K_M.gguf \
  --out-dir .
```
