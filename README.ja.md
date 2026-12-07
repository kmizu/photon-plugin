# photon-plugin（日本語ガイド）

[English](README.md) | [日本語](README.ja.md)

既存の Hugging Face Transformer モデルの重みを **一切書き換えずに（100% 凍結）**、外付けの軽量 FP32 アダプタ（`.safetensors`）とチャンク分割 Prefill ランタイムで **長文の KV キャッシュを約 90% 削減・VRAM をほぼ一定に保つ** プラグインです。
富士通らの論文 [PHOTON (`arXiv:2512.20687v2`)](https://arxiv.org/abs/2512.20687) の階層圧縮アイデアをベースに、既存モデルへ後付けできるように設計しています。

---

## 特徴（v0.4）
- **距離別ピラミッド圧縮（L=2 / L=3 ハイブリッド）＋ L2 解像度ルーティング**：
  - 直近は無圧縮 → 中間は `1/16`（L=2）→ 遠い過去は `1/64`（L=3）へ段階的に圧縮しつつ、L2 解像度のルーティング索引を保持して Needle 検索の希釈を防止。
  - Qwen2.5-1.5B 16K の TTFT を **`11.32s → 3.98s`（2.84倍高速化）**・KV **`-96.8%`** に短縮し、Gemma-4-12B 272K では KV **`-98.3%`**（272,277 tok → 約 4,500 スロット）を達成。
- **Decode 専用 `StaticCache` ＋ `torch.compile`（`inductor` / `cudagraphs`）＋ 高速量子化バックエンド（`--quant-backend`）**：
  - `bnb4` / **`torchao-int4`**（Windows・Linux ともに Triton 不要の `tinygemm`）/ `torchao-int8` / `none`（BF16）を選択可能。
  - RTX 3090（Windows・Triton なし）で `torchao-int4` ＋ `StaticCache` ＋ `cudagraphs` により Qwen2.5-1.5B の定常 Decode が **`15.77 → 57.61 tok/s`（3.65倍高速化）**。
- **低ランクボトルネック・アダプタ（`--rank 32`）＋ BF16 ネイティブ保存**：
  - Gemma-4-12B のアダプタ容量を **`151.3 MB`（FP32）→ `12.7 MB`（`rank=64` BF16, 11.9分の1）/ `6.45 MB`（`rank=32` BF16, 23.5分の1）** まで軽量化。
- **Multi-turn セッション対応（`PhotonSession` / `photon-plugin chat`）**：
  - `base_cache` を常に純粋な圧縮状態に保ち、ターンごとに前ターンの復元ブロックをパージして新しい質問に合う過去ブロックを動的再復元＋新規トークンを逐次ピラミッド圧縮。
- **単一 `model.safetensors` 変換（`--single-safetensors`）** ＋ **v0.3 完全ロスレス最適化**（`lm_head` スキップ・事前確保 KV・Zero-Copy Probe・RecGen アダプタ CPU 退避・CPU RAM 0 MiB の `--offload-dtype recompute`）。

---

## 実測ベンチマーク（RTX 3090 24 GB / 4-bit NF4 / 64 トークン生成）

### 1. Pure Transformer：`Qwen/Qwen2.5-1.5B-Instruct`（全 28 層 Full Attention / アダプタ 33.3 MB）
| 入力長 | 通常 TTFT | PHOTON TTFT | 通常 Decode | PHOTON Decode | 通常 VRAM | PHOTON VRAM | KV 削減 | 合言葉検索 (深度 25%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** (`1,001`) | `0.123s` | `0.774s` | `26.8 tok/s` | `25.8 tok/s` | `1,482 MiB` | **`1,305 MiB`** | `-76.1%` | — |
| **4K** (`4,108`) | `0.883s` | `2.736s` | `29.2 tok/s` | `26.2 tok/s` | `3,212 MiB` | **`1,313 MiB`** | `-89.2%` | **正解** (`MAPLE-SEVEN`) |
| **16K** (`16,561`) | `251.75s` | **`11.32s` (22.2倍)** | `21.4 tok/s` | **`25.9 tok/s` (1.21倍)** | `31,515 MiB` | **`1,337 MiB`** (`-30.2 GB`) | `-92.6%` | **正解** (`COBALT-492`) |
| **16K (v0.4 Pyramid + recompute)** (`16,561`) | `251.75s` | **`3.98s` (63.3倍)** | `21.4 tok/s` | **`24.4 tok/s`** (`torchao-int4`+CG で `57.6 tok/s`) | `31,515 MiB` | **`1,227 MiB`** (CPU `0.0 MiB`) | **`-96.8%`** | Multi-turn **正解** |
| **32K** (`33,174`) | **OOM** | **`22.71s`** | **OOM** | **`24.9 tok/s`** | **OOM** | **`1,384 MiB`** | `-93.2%` | **正解** (`AMBER-KITE`) |

### 2. Hybrid Transformer：`unsloth/gemma-4-12b-it`（Full 8 層 + Sliding 40 層 / アダプタ 151.3 MB）
| 入力長 | 通常 TTFT | PHOTON TTFT | 通常 Decode | PHOTON Decode | 通常 VRAM | PHOTON VRAM | KV 削減 | 合言葉検索 (深度 25%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** (`992`) | `0.633s` | `1.039s` | `9.9 tok/s` | `10.7 tok/s` | `8,804 MiB` | **`8,473 MiB`** | `-76.8%` | — |
| **4K** (`4,176`) | `2.705s` | `3.313s` | `11.2 tok/s` | `11.0 tok/s` | `13,056 MiB` | **`8,492 MiB`** (`-4.5 GB`) | `-89.5%` | **正解** (`MAPLE-SEVEN`) |
| **16K** (`16,997`) | `22.65s` | **`12.89s` (1.76倍)** | `9.7 tok/s` | **`11.1 tok/s` (1.14倍)** | `30,177 MiB` | **`8,546 MiB`** (`-21.1 GB`) | `-92.7%` | **正解** (`COBALT-492`) |
| **32K** (`33,991`) | *(24GB超でスキップ)* | **`26.02s`** | — | **`11.1 tok/s`** | *(>30 GB)* | **`8,601 MiB`** | `-93.2%` | 不正解 (`restore_blocks=6`) |
| **64K** (`68,033`) | *(24GB超でスキップ)* | **`56.28s`** | — | **`10.8 tok/s`** | *(>30 GB)* | **`8,691 MiB`** | `-93.4%` | **正解** (`MAPLE-SEVEN`, `restore_blocks=8`) |
| **100K+** (`106,254`) | *(24GB超でスキップ)* | **`83.01s`** | — | **`11.3 tok/s`** | *(>30 GB)* | **`8,792 MiB`** (`1K比 +319 MB`!) | **`-93.6%`** | **正解** (`COBALT-492`, `restore_blocks=8`) |
| **256K (上限, v0.2 bf16)** (`257,572`) | *(24GB超でスキップ)* | **`216.89s`** | — | **`11.2 tok/s`** | *(>30 GB)* | **`9,237 MiB`** (`1K比 +764 MB`) | **`-93.7%`** | **正解** (`MAPLE-SEVEN`, `restore_blocks=8`) |
| **256K (上限, v0.3 recompute)** (`257,572`) | *(24GB超でスキップ)* | **`202.27s`** | — | **`11.0 tok/s`** | *(>30 GB)* | **`8,613 MiB`** (`v0.2比 -624 MB`, CPU `0.0 MiB`!) | **`-93.7%`** | 16K **正解** (256K sink 付き再計算へ改良) |
| **272K (v0.4 Pyramid L2/L3 + recompute)** (`272,277`) | *(24GB超でスキップ)* | **`204.63s`** (`1,331 tok/s`) | — | **`7.3 tok/s`** | *(>30 GB)* | **`8,705 MiB`** (CPU `0.0 MiB`!) | **`-98.3%`** | 16K **正解** (`-96.0%` KV) |

### 使う前に知っておくポイント
- **効果が出る長さ**：1K〜4K の短文ではチャンク分割＋ルーティング分のオーバーヘッド（約 0.6〜1.0 秒）が出るため、通常版より TTFT がわずかに遅くなります。本領を発揮するのは **8K〜32K 以上の長文** です（24 GB GPU で通常版が共有メモリ落ち／OOM する領域を、ほぼ一定の VRAM でそのまま回せます）。
- **検索 vs 全体要約**：特定箇所の参照（RAG・合言葉・コード検索）は少ない復元ブロック（`restore_blocks=6`）でよく効きます。長文全体の要約では `restore_blocks` を増やすか、アダプタのキャリブレーションを厚くするのが有効です（詳細は [ROADMAP.md](ROADMAP.md)）。

---

## かんたんセットアップ & 使い方（`uv` 前提）

[uv](https://docs.astral.sh/uv/) だけで仮想環境づくりから実行まで一発で完結します。

```bash
git clone https://github.com/kmizu/photon-plugin.git
cd photon-plugin

# 依存パッケージをまとめて導入（Windows/Linux では PyTorch cu128 も自動解決）
uv sync --extra quant --extra fast-quant
```

GitHub から直接 `uv tool` として入れることもできます：
```bash
uv tool install "git+https://github.com/kmizu/photon-plugin.git"
```

### 1. アダプタをキャリブレーション（約 2 分）
```bash
# 例: Gemma-4-12B (4-bit) 向けの FP32 アダプタを作成（1/64 なら --chunk-sizes 4,4,4）
uv run photon-plugin calibrate \
  --model unsloth/gemma-4-12b-it \
  --chunk-sizes 4,4 --steps 100 --lr 2e-4 \
  --out photon_gemma4.safetensors
```

### 2. 単一の `model.safetensors` に変換（ストリーミング・低 RAM）
```bash
uv run photon-plugin export \
  --model unsloth/gemma-4-12b-it \
  --adapter photon_gemma4.safetensors \
  --out ./gemma4-12b-photon-single \
  --single-safetensors \
  --offload-dtype int8
```

### 3. 変換した単一 safetensors フォルダから直接生成・ベンチマーク
```bash
# アダプタ指定なしでそのまま 1 行起動！
uv run photon-plugin generate \
  --model ./gemma4-12b-photon-single \
  --prompt "PHOTONの仕組みを3行で教えて。"

# 対話型の Multi-turn チャットセッション（動的パージ＆再ルーティング対応）
uv run photon-plugin chat \
  --model ./gemma4-12b-photon-single \
  --quant-backend torchao-int4 \
  --offload-dtype recompute

# 1K〜256K の速度・VRAM・合言葉ベンチマーク
uv run photon-plugin benchmark \
  --model ./gemma4-12b-photon-single \
  --lengths 1024,4096,16384,32768 \
  --baseline-max-len 16384 \
  --out bench_gemma4_12b.json
```

### 3. Python から直接使う
```python
from engine import PhotonEngine

engine = PhotonEngine.from_pretrained(
    model_id="unsloth/gemma-4-12b-it",
    adapter_path="photon_plug_gemma4_12b.safetensors",
    load_4bit=True,
    chunk_size=512,
    restore_blocks=6,
)
ids = engine.tok(
    engine.format_chat("ここに長文プロンプト..."),
    return_tensors="pt",
    add_special_tokens=False,
)["input_ids"]
text, stats = engine.generate_photon(ids, max_new_tokens=128, use_restore=True)
print(text)
print(stats)
```

### 4. テスト実行
```bash
uv run python test_photon_plug.py
uv run python test_engine.py
```

128K〜1M トークンへ伸ばすための設計（INT8/再計算オフロード、$L=3$ の 1/64 階層化など）は [ROADMAP.md](ROADMAP.md) にまとめています。
