#!/usr/bin/env python3
"""
Reproducible Apple Silicon (Metal) KV-Cache Benchmark Runner for edge-roofline-lab.

Benchmarks decode (tg128) and chunked prefill (pp512) throughput plus macOS peak
memory metrics across context depths {0, 1024, 4096, 8192, 16384, 32768} and
KV cache types {f16, q8_0, q4_0} using official llama.cpp (`llama-bench`, -fa 1).

Example:
    python3 run_m4_kv_bench.py \
      --llama-bench /path/to/llama-bench \
      --model /path/to/Qwen3-1.7B-Q4_K_M.gguf \
      --out-dir .
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

KV_TYPES = ["f16", "q8_0", "q4_0"]
THROUGHPUT_DEPTHS = [0, 1024, 4096, 8192, 16384, 32768]
MEMORY_DEPTHS = [1024, 8192, 16384, 32768]


def run_cmd(cmd: list[str]) -> tuple[str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout, proc.stderr


def run_throughput_sweep(llama_bench: Path, model_path: Path, out_dir: Path, reps: int) -> None:
    rows: list[dict] = []
    depths_arg = ",".join(str(d) for d in THROUGHPUT_DEPTHS)

    for kv in KV_TYPES:
        print(f"[Throughput] KV={kv} depths={depths_arg} ...", flush=True)
        cmd = [
            str(llama_bench),
            "-m", str(model_path),
            "-ngl", "99",
            "-fa", "1",
            "-ctk", kv,
            "-ctv", kv,
            "-d", depths_arg,
            "-p", "512",
            "-n", "128",
            "-r", str(reps),
            "-o", "json",
        ]
        stdout, _ = run_cmd(cmd)
        for r in json.loads(stdout):
            test_kind = "pp512" if r["n_prompt"] > 0 else "tg128"
            rows.append({
                "model": model_path.name,
                "model_file_gib": round(model_path.stat().st_size / (1024**3), 4),
                "build_commit": r.get("build_commit", ""),
                "gpu_info": r.get("gpu_info", ""),
                "kv_type": kv,
                "flash_attn": r.get("flash_attn", 1),
                "depth": r["n_depth"],
                "test": test_kind,
                "n_prompt": r["n_prompt"],
                "n_gen": r["n_gen"],
                "avg_ts": round(r["avg_ts"], 3),
                "stddev_ts": round(r["stddev_ts"], 3),
            })

    csv_path = out_dir / "m4_kv_throughput.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")


def run_memory_sweep(llama_bench: Path, model_path: Path, out_dir: Path) -> None:
    rows: list[dict] = []
    model_gib = model_path.stat().st_size / (1024**3)
    kv_bytes_per_elem = {"f16": 2.0, "q8_0": 34.0 / 32.0, "q4_0": 18.0 / 32.0}

    for kv in KV_TYPES:
        for d in MEMORY_DEPTHS:
            print(f"[Memory] KV={kv} depth={d} ...", flush=True)
            cmd = [
                "/usr/bin/time", "-l",
                str(llama_bench),
                "-m", str(model_path),
                "-ngl", "99",
                "-fa", "1",
                "-ctk", kv,
                "-ctv", kv,
                "-d", str(d),
                "-p", "0",
                "-n", "16",
                "-r", "1",
                "--no-warmup",
                "-o", "json",
            ]
            _, stderr = run_cmd(cmd)
            m_rss = re.search(r"(\d+)\s+maximum resident set size", stderr)
            m_fp = re.search(r"(\d+)\s+peak memory footprint", stderr)
            max_rss_bytes = int(m_rss.group(1)) if m_rss else 0
            peak_fp_bytes = int(m_fp.group(1)) if m_fp else 0

            kv_theory_gib = (2 * 28 * 8 * 128 * kv_bytes_per_elem[kv] * (d + 16)) / (1024**3)
            rows.append({
                "model": model_path.name,
                "model_file_gib": round(model_gib, 4),
                "kv_type": kv,
                "depth": d,
                "kv_theory_gib": round(kv_theory_gib, 4),
                "theory_weights_plus_kv_gib": round(model_gib + kv_theory_gib, 4),
                "max_rss_gib": round(max_rss_bytes / (1024**3), 4),
                "peak_footprint_gib": round(peak_fp_bytes / (1024**3), 4),
            })

    csv_path = out_dir / "m4_kv_memory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Apple Silicon KV-cache benchmark sweep.")
    parser.add_argument("--llama-bench", type=Path, required=True, help="Path to llama-bench binary")
    parser.add_argument("--model", type=Path, required=True, help="Path to GGUF checkpoint")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory for output CSVs")
    parser.add_argument("--reps", type=int, default=3, help="Repetitions per throughput test")
    args = parser.parse_args()

    if not args.llama_bench.exists() or not args.model.exists():
        print("Error: --llama-bench or --model path does not exist.", file=sys.stderr)
        sys.exit(1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_throughput_sweep(args.llama_bench, args.model, args.out_dir, args.reps)
    run_memory_sweep(args.llama_bench, args.model, args.out_dir)


if __name__ == "__main__":
    main()
