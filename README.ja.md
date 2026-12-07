# photon-plugin（日本語ガイド）

[English](README.md) | [日本語](README.ja.md)

既存の Hugging Face Transformer モデルの重みを **一切書き換えずに（100% 凍結）**、外付けの軽量 FP32 アダプタ（`.safetensors`）とチャンク分割 Prefill ランタイムで **長文の KV キャッシュを約 90% 削減・VRAM をほぼ一定に保つ** プラグインです。
富士通らの論文 [PHOTON (`arXiv:2512.20687v2`)](https://arxiv.org/abs/2512.20687) の階層圧縮アイデアをベースに、既存モデルへ後付けできるように設計しています。

---

## 特徴（v0.3）
- **単一 `model.safetensors` への変換（`--single-safetensors`）**：元モデルの全シャード＋`photon_plug.*` 重み＋メタデータを **1 本の `model.safetensors`** にストリーミング統合（変換時の RAM 消費は ~8 MiB）。`PhotonEngine.from_pretrained("./出力フォルダ")` 1 行でそのままロード可能。
- **完全ロスレスの v0.3 最適化（Gemma-4-12B 256K の Peak VRAM をさらに `-624 MiB` 削減 → `8,613 MiB` / 8.4 GiB！）**：
  - **Prefill 中の `lm_head` スキップ**（Gemma-4 で 1 チャンク約 268 MB の不要 logits 確保を撤廃）
  - **事前確保グローバル KV バッファ**（毎チャンクの `torch.cat` 再確保スパイクを撤廃）
  - **Zero-Copy Probe**（ルーティング時の KV 全体クローンを撤廃し in-place crop）
  - **RecGen 準拠のアダプタ BF16 化＋Decode 時 CPU 退避**（Decode 中の GPU アダプタ常駐 0 MB）
- **3 種類の CPU オフロード（`--offload-dtype`）**：`int8`（RAM 半減・デフォルト）/ `bf16`（ロスレス＋`k==v` 自動重複排除）/ `recompute`（**CPU RAM 0.0 MiB・量子化誤差ゼロ**、トークン ID のみ保持して選択ブロックだけオンデマンド再計算）。
- **任意階層の圧縮（`4×4=1/16` / `4×4×4=1/64`）** ＋ **ハイブリッドモデル自動対応**（Gemma-4 等）。

---

## 実測ベンチマーク（RTX 3090 24 GB / 4-bit NF4 / 64 トークン生成）

### 1. Pure Transformer：`Qwen/Qwen2.5-1.5B-Instruct`（全 28 層 Full Attention / アダプタ 33.3 MB）
| 入力長 | 通常 TTFT | PHOTON TTFT | 通常 Decode | PHOTON Decode | 通常 VRAM | PHOTON VRAM | KV 削減 | 合言葉検索 (深度 25%) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1K** (`1,001`) | `0.123s` | `0.774s` | `26.8 tok/s` | `25.8 tok/s` | `1,482 MiB` | **`1,305 MiB`** | `-76.1%` | — |
| **4K** (`4,108`) | `0.883s` | `2.736s` | `29.2 tok/s` | `26.2 tok/s` | `3,212 MiB` | **`1,313 MiB`** | `-89.2%` | **正解** (`MAPLE-SEVEN`) |
| **16K** (`16,561`) | `251.75s` | **`11.32s` (22.2倍)** | `21.4 tok/s` | **`25.9 tok/s` (1.21倍)** | `31,515 MiB` | **`1,337 MiB`** (`-30.2 GB`) | `-92.6%` | **正解** (`COBALT-492`) |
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
uv sync --extra quant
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
