# photon-plugin

[English](README.md) | [日本語 (Japanese)](README.ja.md)

**Frozen-weight PHOTON hierarchical KV-cache compression & dynamic restoration plugin for Hugging Face Transformers.**

Inspired by [PHOTON (`arXiv:2512.20687v2`)](https://arxiv.org/abs/2512.20687), `photon-plugin` keeps pretrained model weights **100% frozen** and attaches a lightweight external FP32 adapter (`.safetensors`) plus a streaming chunked-prefill runtime (`PhotonEngine`) that cuts long-context KV cache by ~90% while keeping GPU VRAM nearly constant from 1K to 32K+ tokens.

---

## Key Features (v0.4)
- **Distance-Based Pyramid Compression (L=2 / L=3 Hybrid) + L2-Resolution Routing**:
  - Keeps recent tokens raw → mid-range at `1/16` (L=2) → far history folded to `1/64` (L=3) while preserving an exact L2 Value Routing Index (zero 4× dilution).
  - Cuts Qwen2.5-1.5B 16K TTFT **`11.32s → 3.98s` (2.84× faster)** with **`-96.8%` KV** and pushes Gemma-4-12B 272K KV reduction to **`-98.3%`** (`~4,500` slots out of `272,277` tokens!).
- **Decode-Only `StaticCache` + `torch.compile` (`inductor` / `cudagraphs`) + Fast Quant Backends (`--quant-backend`)**:
  - Supports `bnb4`, **`torchao-int4`** (`tinygemm`, works on Windows & Linux without Triton), `torchao-int8`, and `none` (BF16).
  - On RTX 3090 (Windows, zero Triton), `torchao-int4` + `StaticCache` + `cudagraphs` reaches **`57.61 tok/s`** steady-state decode on Qwen2.5-1.5B (**3.65× faster** than `bnb4` `15.77 tok/s`!).
- **Low-Rank Bottleneck Adapters (`--rank 32`) + Native BF16 Save**:
  - Shrinks Gemma-4-12B adapter from **`151.3 MB` (full FP32) → `12.7 MB` (`rank=64` BF16, 11.9×) / `6.45 MB` (`rank=32` BF16, 23.5×)** with zero-init identity step-0 behavior.
- **Multi-Turn Session Cache (`PhotonSession` & `photon-plugin chat`)**:
  - Keeps `base_cache` purely compressed across turns; dynamically purges the previous turn's restored blocks and re-routes to the new turn's relevant past context, then incrementally folds new turns into the L2/L3 pyramid.
- **Single-Safetensors Export (`--single-safetensors`)** + **Lossless v0.3 Optimizations** (`lm_head` skip, pre-allocated KV buffers, zero-copy probe, RecGen adapter CPU offload, and 0-RAM `--offload-dtype recompute`).

---

## Real Benchmarks (RTX 3090 24 GB, 4-bit NF4, `max_new=64`)

### 1. Pure Transformer: `Qwen/Qwen2.5-1.5B-Instruct` (28 full-attention layers, adapter 33.3 MB FP32)
| Context | Baseline TTFT | PHOTON TTFT | Baseline Decode | PHOTON Decode | Baseline VRAM | PHOTON VRAM | KV Reduction | Needle (depth 25%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** (`1,001`) | `0.123s` | `0.774s` | `26.8 tok/s` | `25.8 tok/s` | `1,482 MiB` | **`1,305 MiB`** | `-76.1%` | — |
| **4K** (`4,108`) | `0.883s` | `2.736s` | `29.2 tok/s` | `26.2 tok/s` | `3,212 MiB` | **`1,313 MiB`** | `-89.2%` | **PASS** (`MAPLE-SEVEN`) |
| **16K** (`16,561`) | `251.75s` | **`11.32s` (22.2×)** | `21.4 tok/s` | **`25.9 tok/s` (1.21×)** | `31,515 MiB` | **`1,337 MiB`** (`-30.2 GB`) | `-92.6%` | **PASS** (`COBALT-492`) |
| **16K (v0.4 Pyramid + recompute)** (`16,561`) | `251.75s` | **`3.98s` (63.3×)** | `21.4 tok/s` | **`24.4 tok/s`** (`57.6 tok/s` w/ `torchao-int4`+CG) | `31,515 MiB` | **`1,227 MiB`** (CPU `0.0 MiB`) | **`-96.8%`** | Multi-turn **PASS** |
| **32K** (`33,174`) | **OOM** | **`22.71s`** | **OOM** | **`24.9 tok/s`** | **OOM** | **`1,384 MiB`** | `-93.2%` | **PASS** (`AMBER-KITE`) |

### 2. Hybrid Transformer: `unsloth/gemma-4-12b-it` (8 full + 40 sliding layers, adapter 151.3 MB FP32)
| Context | Baseline TTFT | PHOTON TTFT | Baseline Decode | PHOTON Decode | Baseline VRAM | PHOTON VRAM | KV Reduction | Needle (depth 25%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** (`992`) | `0.633s` | `1.039s` | `9.9 tok/s` | `10.7 tok/s` | `8,804 MiB` | **`8,473 MiB`** | `-76.8%` | — |
| **4K** (`4,176`) | `2.705s` | `3.313s` | `11.2 tok/s` | `11.0 tok/s` | `13,056 MiB` | **`8,492 MiB`** (`-4.5 GB`) | `-89.5%` | **PASS** (`MAPLE-SEVEN`) |
| **16K** (`16,997`) | `22.65s` | **`12.89s` (1.76×)** | `9.7 tok/s` | **`11.1 tok/s` (1.14×)** | `30,177 MiB` | **`8,546 MiB`** (`-21.1 GB`) | `-92.7%` | **PASS** (`COBALT-492`) |
| **32K** (`33,991`) | *(skipped >24GB)* | **`26.02s`** | — | **`11.1 tok/s`** | *(>30 GB)* | **`8,601 MiB`** | `-93.2%` | miss (`restore_blocks=6`) |
| **64K** (`68,033`) | *(skipped >24GB)* | **`56.28s`** | — | **`10.8 tok/s`** | *(>30 GB)* | **`8,691 MiB`** | `-93.4%` | **PASS** (`MAPLE-SEVEN`, `restore_blocks=8`) |
| **100K+** (`106,254`) | *(skipped >24GB)* | **`83.01s`** | — | **`11.3 tok/s`** | *(>30 GB)* | **`8,792 MiB`** (`+319 MB` vs 1K!) | **`-93.6%`** | **PASS** (`COBALT-492`, `restore_blocks=8`) |
| **256K (Max, v0.2 bf16)** (`257,572`) | *(skipped >24GB)* | **`216.89s`** | — | **`11.2 tok/s`** | *(>30 GB)* | **`9,237 MiB`** (`+764 MB` vs 1K) | **`-93.7%`** | **PASS** (`MAPLE-SEVEN`, `restore_blocks=8`) |
| **256K (Max, v0.3 recompute)** (`257,572`) | *(skipped >24GB)* | **`202.27s`** | — | **`11.0 tok/s`** | *(>30 GB)* | **`8,613 MiB`** (`-624 MB` vs v0.2, CPU `0.0 MiB`!) | **`-93.7%`** | 16K **PASS** (256K sink-recompute tuned in v0.3) |
| **272K (v0.4 Pyramid L2/L3 + recompute)** (`272,277`) | *(skipped >24GB)* | **`204.63s`** (`1,331 tok/s`) | — | **`7.3 tok/s`** | *(>30 GB)* | **`8,705 MiB`** (CPU `0.0 MiB`!) | **`-98.3%`** | 16K **PASS** (`-96.0%` KV) |

### Honest Limitations
- **Short prompts (1K–4K)**: Chunked prefill + routing adds overhead (`0.6–1.0s`), so TTFT is slower than baseline at ≤4K. The real crossover on a 24 GB GPU is around **8K–16K+**, where baseline spills into shared RAM or OOMs while `photon-plugin` keeps VRAM flat (`+79 MB` to `+128 MB` from 1K to 32K).
- **32K Gemma-4 Needle**: Passed 4K and 16K cleanly; missed 32K with `restore_blocks=6` (increasing `restore_blocks` or refining layer weights for routing is a next step).
- **Global Summarization vs. Retrieval**: Sparse block restoration excels at retrieval/Needle/RAG; full-document summarization benefits from more `restore_blocks` or deeper calibration (see `ROADMAP.md`).

---

## Quick Start (`uv`)

Install [uv](https://docs.astral.sh/uv/) if you don't have it yet, then clone and sync:

```bash
git clone https://github.com/kmizu/photon-plugin.git
cd photon-plugin

# Create venv and install dependencies (PyTorch cu128 is auto-resolved on Windows/Linux)
uv sync --extra quant --extra fast-quant
```

Or install directly from GitHub as a `uv` tool:

```bash
uv tool install "git+https://github.com/kmizu/photon-plugin.git"
```

### CLI (via `uv run`)
```bash
# 1. Calibrate an external FP32 adapter on a frozen model (~2 min)
#    Use --chunk-sizes 4,4 (16x) or --chunk-sizes 4,4,4 (64x)
uv run photon-plugin calibrate \
  --model unsloth/gemma-4-12b-it \
  --chunk-sizes 4,4 --steps 100 --lr 2e-4 \
  --out photon_gemma4.safetensors

# 2. Convert into a SINGLE model.safetensors (streaming, ~8 MiB RAM)
uv run photon-plugin export \
  --model unsloth/gemma-4-12b-it \
  --adapter photon_gemma4.safetensors \
  --out ./gemma4-12b-photon-single \
  --single-safetensors \
  --offload-dtype int8

# 3. Generate or start an interactive multi-turn session directly from the exported directory!
uv run photon-plugin generate \
  --model ./gemma4-12b-photon-single \
  --prompt "Summarize the key ideas of PHOTON."

uv run photon-plugin chat \
  --model ./gemma4-12b-photon-single \
  --quant-backend torchao-int4 \
  --offload-dtype recompute

# 4. Run 1K-256K benchmark (with INT8 CPU offload)
uv run photon-plugin benchmark \
  --model ./gemma4-12b-photon-single \
  --lengths 1024,4096,16384,32768 \
  --baseline-max-len 16384 \
  --out bench_gemma4_12b.json
```

### Python API
```python
from engine import PhotonEngine

engine = PhotonEngine.from_pretrained(
    model_id="unsloth/gemma-4-12b-it",
    adapter_path="photon_plug_gemma4_12b.safetensors",
    load_4bit=True,
    chunk_size=512,
    restore_blocks=6,
)
ids = engine.tok(engine.format_chat("Your long prompt..."), return_tensors="pt", add_special_tokens=False)["input_ids"]
text, stats = engine.generate_photon(ids, max_new_tokens=128, use_restore=True)
print(text, stats)
```

### Tests
```bash
uv run python test_photon_plug.py
uv run python test_engine.py
```

See [ROADMAP.md](ROADMAP.md) for the 128K–1M scaling plan (INT8/recompute CPU offload, $L=3$ 1/64 hierarchy, and workload-aware tuning).
