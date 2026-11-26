# First-Principles Analytical Methodology

`edge-roofline-lab` computes transparent, zero-GPU hardware-aware diagnostics directly from published model architecture files (Hugging Face `config.json`) and published hardware datasheet metrics.

## 1. Unit Conventions

- **Memory footprint & VRAM/UMA capacity**: Binary GiB ($1024^3\text{ bytes}$), displayed as `GB` to align with standard OS and GPU monitors (`nvidia-smi`, macOS Activity Monitor, iOS jetsam limits).
- **Hardware bandwidth & peak compute**: Decimal $\text{GB/s}$ ($10^9\text{ bytes/s}$) and decimal $\text{TFLOPS}$ / $\text{TOPS}$ ($10^{12}\text{ ops/s}$), matching vendor datasheets.
- **Roofline latency & arithmetic intensity**: Computed directly on raw bytes and raw operations for strict dimensional consistency.

## 2. Parameter Separation: Backbone vs. Vocabulary/Codebook vs. Frontend

Separating the vocabulary/codebook matrix from Transformer layers exposes an often-overlooked edge bottleneck: modern multilingual models carry $V \approx 128\text{K}\text{--}152\text{K}$ vocabularies that can account for 15–35% of total weight memory on sub-4B models.

- **Decoder Transformer Backbone (per layer)**:
  $$P_{\text{attn}} = d \cdot (n_q d_h) + 2 d \cdot (n_{\text{kv}} d_h) + (n_q d_h) \cdot d$$
  $$P_{\text{mlp}} = k_{\text{mlp}} \cdot d \cdot d_{\text{ff}}, \quad k_{\text{mlp}} = \begin{cases} 3 & \text{SwiGLU / gated} \\ 2 & \text{standard GELU} \end{cases}$$
  Encoder-decoder models (e.g., Whisper) add cross-attention projections per decoder layer.
- **Vocabulary / Codebook Table**:
  $$P_{\text{vocab,orig}} = n_{\text{tables}} \cdot (V \cdot d), \quad n_{\text{tables}} = \begin{cases} 1 & \text{tied embeddings} \\ 2 & \text{untied input + lm\_head} \end{cases}$$
- **Rank-Adaptive SVD Vocabulary Factorization**:
  Factorizing a $V \times d$ table at rank $r$ ($W \approx U V^\top$, $U \in \mathbb{R}^{V \times r}$, $V^\top \in \mathbb{R}^{r \times d}$) yields:
  $$P_{\text{vocab,SVD}}(r) = n_{\text{tables}} \cdot \min\bigl(V d,\; r (V + d)\bigr)$$
  This reduces both **static weight memory** and **per-token LM-head memory traffic** during autoregressive decode.
- **Sub-8-Bit Quantization Metadata Overhead**:
  For $\le 4\text{-bit}$ group-wise quantization (default group size $g = 128$), FP16 scale and zero-point overhead adds $32 / g = 0.25\text{ bits/param}$.

## 3. GQA / MHA KV-Cache Scaling & Closed-Form Max Context

For batch size $B$, context length $S$, $L$ decoder layers, $n_{\text{kv}}$ KV heads, head dimension $d_h$, and effective KV bit-width $b_{\text{kv}}$:

$$\text{Bytes}_{\text{KV,self}}(S) = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot \frac{b_{\text{kv}}}{8}$$

Encoder-decoder ASR models (e.g., Whisper) additionally cache cross-attention keys/values across $S_{\text{enc}} = 1500$ audio encoder frames.

Given usable memory budget $M_{\text{budget}}$ and fixed non-self-KV bytes $M_{\text{fixed}}$ (weights + cross-KV + chunked activation/runtime headroom), the exact maximum context length before OOM is:

$$S_{\max} = \left\lfloor \frac{\max(0,\; M_{\text{budget}} - M_{\text{fixed}})}{2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot B \cdot (b_{\text{kv}} / 8)} \right\rfloor$$

## 4. Roofline Model (Prefill, Decode, and ASR RTF)

Following Williams, Waterman & Patterson (2009), the hardware **ridge point** (machine balance) is:

$$I_{\text{ridge}} = \frac{C_{\text{peak}}\ (\text{TOP/s}) \times 1000}{BW\ (\text{GB/s})} \quad [\text{OPs/Byte}]$$

- **Decode step** (1 new token per sequence at context $S$):
  $$\text{FLOPs}_{\text{dec}} = B \cdot \left(2(P_{\text{backbone}} + P_{\text{lm\_head,eff}}) + 4 L n_q d_h S\right)$$
  $$\text{Bytes}_{\text{dec}} = \text{Bytes}_{\text{weights,active}} + \text{Bytes}_{\text{KV}}(S, B)$$
  $$I_{\text{dec}} = \frac{\text{FLOPs}_{\text{dec}}}{\text{Bytes}_{\text{dec}}}, \qquad \text{Throughput}_{\text{dec}} = \frac{B}{\max(\text{FLOPs}_{\text{dec}} / C_{\text{peak}},\; \text{Bytes}_{\text{dec}} / BW)}$$
- **Prefill step** ($S_p$ prompt tokens + optional Vision/Audio encoder frontend):
  $$\text{FLOPs}_{\text{prefill}} = B S_p \left(2 P_{\text{backbone}} + 2 L n_q d_h S_p\right) + 2 B P_{\text{lm\_head,eff}} + \text{FLOPs}_{\text{frontend}}$$
- **Speech ASR Real-Time Factor (RTF)**:
  For a 30-second audio chunk producing $N_{\text{tok}}$ output tokens (default $3.0\text{ tok/s} \times 30\text{ s} = 90$ tokens):
  $$\text{RTF} = \frac{t_{\text{audio\_encoder}}(30\text{ s}) + N_{\text{tok}} \cdot t_{\text{dec}}}{30\text{ s}}$$
  $\text{RTF} < 1.0$ indicates faster-than-real-time transcription.

## 5. Pareto-Optimal Recipe Recommendation

The sweep evaluates standard precision recipes (`FP16`, `W8A16`, `W4A16`, `W4A8`, `INT4+KV4`) crossed with Rank-Adaptive SVD ranks ($r \in \{\text{Full}, 128, 64, 32, 16\}$), filters out OOM candidates, and extracts the non-dominated Pareto frontier over $(\text{Decode tok/s} \uparrow,\; \text{Analytical Quality Proxy} \uparrow,\; \text{Total Memory} \downarrow)$.
