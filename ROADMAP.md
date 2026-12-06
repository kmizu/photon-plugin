# photon-plugin Scaling Roadmap (128K – 1M Context)

This document captures the architectural extensions needed to scale `photon-plugin` beyond 32K toward 128K–1M tokens on consumer GPUs.

## 1. Zero-Bottleneck CPU Offload (RAM Efficiency)
- **Current (v0.1)**: Offloads raw KV blocks to CPU RAM in `bf16`.
  - For hybrid MQA models like **Gemma-4-12B** (8 full-attention layers, `n_kv_heads=1`), 128K tokens take only ~1–2 GB of CPU RAM.
  - For pure full-attention models (e.g., 32B dense models with 64 layers), 128K raw `bf16` KV in CPU RAM becomes heavy.
- **Next steps**:
  1. **Per-block INT8 / FP8 CPU Offload** (`offload_dtype="int8"`): Symmetric per-channel/per-block quantization cuts CPU RAM usage and H2D transfer bandwidth in half with negligible accuracy loss.
  2. **Token-ID-Only On-Demand Recompute**: Store only token IDs (plus lightweight chunk metadata) instead of raw KV; when routing selects top-`k` blocks (e.g. 6 blocks = 96 tokens), recompute only those blocks on-the-fly -> near-zero CPU RAM overhead even at 1M tokens.

## 2. Deeper Hierarchy ($L=3$: $4 \times 4 \times 4 = 1/64$)
- At 1M tokens, $L=2$ ($4 \times 4 = 1/16$) still leaves ~64K coarse slots on GPU.
- Generalizing `HierarchicalStreamCompressor` from `(c1, c2)` to an arbitrary tuple `chunk_sizes=(4, 4, 4)` compresses 1M tokens down to **~15.6K coarse slots** on GPU, keeping attention $O((T/64)^2)$ fast and bounded.
- Two-stage routing ($L=3 \to L=2 \to$ raw blocks) keeps lookup $O(T/64)$ with minimal latency.

## 3. Workload-Aware Tuning: Retrieval vs. Global Summarization
- **Retrieval / Needle / RAG / Codebase Lookup**:
  - Works at near-100% accuracy even with small `restore_blocks` (e.g. `6` blocks = 96 tokens) using RoPE-free Centered Value Routing + neighbor boundary expansion.
- **Global Summarization / Cross-Document Synthesis**:
  - Needs broad coverage across the entire document rather than a few sparse spikes.
  - Two levers:
    1. Increase `restore_blocks` (or use stratified sampling across coarse segments).
    2. Invest more calibration steps / diverse long-document distillation data into the 1/16 `Chunker + Converter` weights so the compressed stream itself retains richer thematic summaries.
