"""PHOTON-Plug: Frozen-weight hierarchical KV-cache compression & restoration adapter.

Inspired by PHOTON (arXiv:2512.20687v2):
- Arbitrary L-level hierarchical Chunker (default chunk_sizes=(4, 4) -> 16x;
  also supports L=3 chunk_sizes=(4, 4, 4) -> 64x for 1M-token contexts)
- Context Converter (U): expands each coarse slot into R effective conditioning KV slots
- Local Raw Window (W) + Raw Sink preservation (keep_sink=4)
- Hybrid model support: compresses only target_layers (e.g. full_attention in Gemma-4),
  passing sliding_attention / linear_attention layers through untouched.

All base model weights stay 100% frozen; only this lightweight FP32 adapter is trained
and saved separately as safetensors (or bundled via `photon-plugin export`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import DynamicCache


def make_like_cache(src: DynamicCache) -> DynamicCache:
    """Create a fresh DynamicCache preserving per-layer types (e.g. DynamicSlidingWindowLayer)."""
    dst = DynamicCache()
    dst.layers = []
    for lay in src.layers:
        new_lay = copy.copy(lay)
        new_lay.keys = None
        new_lay.values = None
        new_lay.is_initialized = False
        dst.layers.append(new_lay)
    return dst


def set_layer_kv(cache: DynamicCache, idx: int, k: torch.Tensor, v: torch.Tensor, src_layer=None):
    """Assign (k, v) to cache.layers[idx] while keeping sliding-window metadata intact."""
    lay = cache.layers[idx]
    lay.keys = k
    lay.values = v
    lay.is_initialized = True
    lay.dtype = k.dtype
    lay.device = k.device
    if src_layer is not None and hasattr(src_layer, 'cumulative_length'):
        lay.cumulative_length = src_layer.cumulative_length
    elif hasattr(lay, 'cumulative_length'):
        lay.cumulative_length = k.shape[2]


@dataclass
class PhotonPlugConfig:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    c1: int = 4
    c2: int = 4
    chunk_sizes: tuple[int, ...] | None = None  # If set, overrides (c1, c2) e.g. (4, 4, 4) for 64x
    r_expand: int = 1
    local_window: int = 64
    keep_sink: int = 4
    target_layers: tuple[int, ...] | None = None  # None = all layers
    rank: int = 0  # 0 = full-rank legacy; >0 = LoRA-style low-rank bottleneck (e.g. 32 or 64)

    def __post_init__(self):
        if self.chunk_sizes is None:
            self.chunk_sizes = (self.c1, self.c2)
        else:
            self.chunk_sizes = tuple(int(c) for c in self.chunk_sizes)
            self.c1 = self.chunk_sizes[0]
            self.c2 = self.chunk_sizes[1] if len(self.chunk_sizes) > 1 else 1

    @property
    def chunk_total(self) -> int:
        return math.prod(self.chunk_sizes)

    @property
    def compression_ratio(self) -> float:
        return self.chunk_total / self.r_expand

    @property
    def active_layers(self) -> tuple[int, ...]:
        if self.target_layers is None:
            return tuple(range(self.n_layers))
        return tuple(self.target_layers)


class HierarchicalStreamCompressor(nn.Module):
    """Compresses a single KV tensor stream [B, H, T, D] across arbitrary L hierarchy levels.

    Initialized to exact uniform mean pooling (zero-init residual projections)
    so step-0 behavior is already stable and non-destructive.
    """

    def __init__(
        self,
        head_dim: int,
        chunk_sizes: tuple[int, ...] = (4, 4),
        r_expand: int = 1,
        rank: int = 0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.chunk_sizes = tuple(int(c) for c in chunk_sizes)
        self.r_expand = r_expand
        self.rank = int(rank)

        self.scorers = nn.ModuleList([nn.Linear(head_dim, 1) for _ in self.chunk_sizes])
        if self.rank > 0:
            self.projs = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(c * head_dim, self.rank, bias=False),
                    nn.Linear(self.rank, head_dim, bias=True),
                )
                for c in self.chunk_sizes
            ])
            self.conv_proj = nn.Sequential(
                nn.Linear(head_dim, self.rank, bias=False),
                nn.Linear(self.rank, r_expand * head_dim, bias=True),
            )
        else:
            self.projs = nn.ModuleList([nn.Linear(c * head_dim, head_dim) for c in self.chunk_sizes])
            self.conv_proj = nn.Linear(head_dim, r_expand * head_dim)

        # Context Converter: 1 -> R
        self.conv_norm = nn.LayerNorm(head_dim)
        self.out_scale = nn.Parameter(torch.ones(1, 1, 1, head_dim))

        self._init_identity_like()

    def _init_identity_like(self):
        for s, p in zip(self.scorers, self.projs):
            nn.init.zeros_(s.weight)
            nn.init.zeros_(s.bias)
            if isinstance(p, nn.Sequential):
                nn.init.kaiming_uniform_(p[0].weight, a=math.sqrt(5))
                nn.init.zeros_(p[1].weight)
                nn.init.zeros_(p[1].bias)
            else:
                nn.init.zeros_(p.weight)
                nn.init.zeros_(p.bias)
        if isinstance(self.conv_proj, nn.Sequential):
            nn.init.kaiming_uniform_(self.conv_proj[0].weight, a=math.sqrt(5))
            nn.init.zeros_(self.conv_proj[1].weight)
            nn.init.zeros_(self.conv_proj[1].bias)
        else:
            nn.init.zeros_(self.conv_proj.weight)
            nn.init.zeros_(self.conv_proj.bias)

    def fold_coarse(self, x_coarse: torch.Tensor, factor: int = 4) -> torch.Tensor:
        """Fold `factor` consecutive coarse slots [B, H, M, D] -> [B, H, M//factor, D] for Pyramid L3."""
        B, H, M, D = x_coarse.shape
        n_super = M // factor
        if n_super == 0:
            return x_coarse[:, :, :0, :]
        x_use = x_coarse[:, :, :n_super * factor, :]
        # If the adapter was trained with a 3rd hierarchy level of matching size, use it; else mean-pool
        if len(self.chunk_sizes) >= 3 and self.chunk_sizes[2] == factor:
            orig_dtype = x_use.dtype
            work_dtype = self.scorers[2].weight.dtype
            out = self._chunk_step(x_use.to(work_dtype), factor, self.scorers[2], self.projs[2])
            return out.to(orig_dtype)
        return x_use.view(B, H, n_super, factor, D).mean(dim=-2)

    def _chunk_step(
        self,
        x: torch.Tensor,
        chunk_size: int,
        scorer: nn.Linear,
        proj: nn.Linear,
    ) -> torch.Tensor:
        B, H, T, D = x.shape
        M = T // chunk_size
        chunks = x.view(B, H, M, chunk_size, D)
        weights = F.softmax(scorer(chunks), dim=-2)  # [B, H, M, C, 1]
        pooled = (chunks * weights).sum(dim=-2)  # [B, H, M, D]
        delta = proj(chunks.reshape(B, H, M, chunk_size * D))
        return pooled + delta

    def encode_hierarchy(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return list of latent streams [level_1, level_2, ..., level_L]."""
        work_dtype = self.scorers[0].weight.dtype
        cur = x.to(work_dtype)
        levels = []
        for c, scorer, proj in zip(self.chunk_sizes, self.scorers, self.projs):
            cur = self._chunk_step(cur, c, scorer, proj)
            levels.append(cur)
        return levels

    def convert(self, x_top: torch.Tensor) -> torch.Tensor:
        """Expand top-level coarse latents [B, H, M_L, D] -> [B, H, M_L*R, D]."""
        B, H, M_top, D = x_top.shape
        delta = self.conv_proj(self.conv_norm(x_top)).view(B, H, M_top, self.r_expand, D)
        base = x_top.unsqueeze(-2).expand(B, H, M_top, self.r_expand, D)
        out = (base + delta).reshape(B, H, M_top * self.r_expand, D)
        return out * self.out_scale

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress [B, H, T, D] -> ([B, H, T/prod(C)*R, D], rec_loss)."""
        orig_dtype = x.dtype
        levels = self.encode_hierarchy(x)
        out = self.convert(levels[-1])

        if self.training or torch.is_grad_enabled():
            B, H, T, D = x.shape
            block = math.prod(self.chunk_sizes)
            M_top = T // block
            orig_mean = x.float().view(B, H, M_top, block, D).mean(dim=-2)
            rec_mean = out.float().view(B, H, M_top, self.r_expand, D).mean(dim=-2)
            rec_loss = (1.0 - F.cosine_similarity(rec_mean, orig_mean, dim=-1)).mean()
        else:
            rec_loss = out.new_zeros(())

        return out.to(orig_dtype), rec_loss


class LayerPhotonAdapter(nn.Module):
    """Per-layer K and V hierarchical compressor + converter."""

    def __init__(self, cfg: PhotonPlugConfig):
        super().__init__()
        self.k_comp = HierarchicalStreamCompressor(cfg.head_dim, cfg.chunk_sizes, cfg.r_expand, rank=cfg.rank)
        self.v_comp = HierarchicalStreamCompressor(cfg.head_dim, cfg.chunk_sizes, cfg.r_expand, rank=cfg.rank)

    def forward(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k_c, k_rec = self.k_comp(k)
        v_c, v_rec = self.v_comp(v)
        return k_c, v_c, 0.5 * (k_rec + v_rec)

    def fold_l2_to_l3(
        self, k_l2: torch.Tensor, v_l2: torch.Tensor, factor: int = 4
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold `factor` consecutive L2 compressed slots into 1 L3 super-slot."""
        return self.k_comp.fold_coarse(k_l2, factor=factor), self.v_comp.fold_coarse(v_l2, factor=factor)


def _upgrade_legacy_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map v0.1 keys (score1/score2/proj1/proj2) to v0.2 ModuleList keys (scorers.0/1, projs.0/1)."""
    out = {}
    for k, v in sd.items():
        nk = (
            k.replace('.score1.', '.scorers.0.')
            .replace('.score2.', '.scorers.1.')
            .replace('.proj1.', '.projs.0.')
            .replace('.proj2.', '.projs.1.')
        )
        out[nk] = v
    return out


class PhotonPlug(nn.Module):
    """Full-model external FP32 PHOTON KV compression adapter."""

    def __init__(self, cfg: PhotonPlugConfig):
        super().__init__()
        self.cfg = cfg
        self.active_set = set(cfg.active_layers)
        self.adapters = nn.ModuleDict({
            str(i): LayerPhotonAdapter(cfg) for i in cfg.active_layers
        })

    @classmethod
    def from_model_config(
        cls,
        model_config,
        c1: int = 4,
        c2: int = 4,
        chunk_sizes: tuple[int, ...] | None = None,
        r_expand: int = 1,
        local_window: int = 64,
        keep_sink: int = 4,
        rank: int = 0,
    ) -> 'PhotonPlug':
        tcfg = getattr(model_config, 'text_config', model_config)
        n_layers = getattr(tcfg, 'num_hidden_layers', None) or getattr(tcfg, 'n_layer')
        n_heads = getattr(tcfg, 'num_attention_heads', None) or getattr(tcfg, 'n_head')
        layer_types = getattr(tcfg, 'layer_types', None)
        per_layer = getattr(tcfg, 'per_layer_config', None)
        if layer_types is not None and any(t == 'full_attention' for t in layer_types):
            target_layers = tuple(i for i, t in enumerate(layer_types) if t == 'full_attention')
            if per_layer is not None:
                lcfg = per_layer[target_layers[0]]
                n_kv_heads = getattr(lcfg, 'num_key_value_heads', n_heads)
                head_dim = getattr(lcfg, 'head_dim', None) or (getattr(tcfg, 'hidden_size') // n_heads)
            else:
                n_kv_heads = getattr(tcfg, 'num_global_key_value_heads', None) or getattr(tcfg, 'num_key_value_heads', None) or n_heads
                head_dim = getattr(tcfg, 'global_head_dim', None) or getattr(tcfg, 'head_dim', None) or ((getattr(tcfg, 'hidden_size', None) or getattr(tcfg, 'n_embd')) // n_heads)
        else:
            target_layers = None
            n_kv_heads = getattr(tcfg, 'num_key_value_heads', None) or n_heads
            hidden = getattr(tcfg, 'hidden_size', None) or getattr(tcfg, 'n_embd')
            head_dim = getattr(tcfg, 'head_dim', None) or (hidden // n_heads)
        cfg = PhotonPlugConfig(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            c1=c1,
            c2=c2,
            chunk_sizes=chunk_sizes,
            r_expand=r_expand,
            local_window=local_window,
            keep_sink=keep_sink,
            target_layers=target_layers,
            rank=rank,
        )
        return cls(cfg)

    def compress_cache(
        self,
        past_key_values: DynamicCache,
        keep_tail: int | None = None,
        keep_sink: int | None = None,
    ) -> tuple[DynamicCache, torch.Tensor, dict]:
        """Compress the middle of a DynamicCache: [raw sink | compressed middle | raw tail]."""
        if keep_tail is None:
            keep_tail = self.cfg.local_window
        if keep_sink is None:
            keep_sink = self.cfg.keep_sink
        block = self.cfg.chunk_total

        new_cache = make_like_cache(past_key_values)
        rec_losses = []
        orig_len = 0
        sink_len = 0
        comp_slots = 0
        raw_tail_len = 0

        for i in range(self.cfg.n_layers):
            src_lay = past_key_values.layers[i]
            k = src_lay.keys
            v = src_lay.values
            if i not in self.active_set:
                set_layer_kv(new_cache, i, k.clone(), v.clone(), src_layer=src_lay)
                continue

            adapter = self.adapters[str(i)]
            T = k.shape[2]
            orig_len = T
            actual_sink = min(keep_sink, T)
            compressible = max(0, T - actual_sink - keep_tail)
            n_blocks = compressible // block
            cut_end = actual_sink + n_blocks * block

            if n_blocks > 0:
                k_mid = k[:, :, actual_sink:cut_end, :]
                v_mid = v[:, :, actual_sink:cut_end, :]
                k_c, v_c, r_loss = adapter(k_mid, v_mid)
                rec_losses.append(r_loss)

                k_parts = []
                v_parts = []
                if actual_sink > 0:
                    k_parts.append(k[:, :, :actual_sink, :])
                    v_parts.append(v[:, :, :actual_sink, :])
                k_parts.append(k_c)
                v_parts.append(v_c)
                if cut_end < T:
                    k_parts.append(k[:, :, cut_end:, :])
                    v_parts.append(v[:, :, cut_end:, :])
                k_out = torch.cat(k_parts, dim=2)
                v_out = torch.cat(v_parts, dim=2)
                sink_len = actual_sink
                comp_slots = k_c.shape[2]
                raw_tail_len = T - cut_end
            else:
                k_out, v_out = k.clone(), v.clone()
                sink_len = 0
                comp_slots = 0
                raw_tail_len = T

            set_layer_kv(new_cache, i, k_out, v_out)

        mean_rec = (
            torch.stack(rec_losses).mean()
            if rec_losses
            else torch.tensor(0.0, device=past_key_values.layers[0].keys.device)
        )
        stats = {
            'orig_tokens': orig_len,
            'sink_tokens': sink_len,
            'compressed_prefix_tokens': max(0, orig_len - sink_len - raw_tail_len),
            'compressed_slots': comp_slots,
            'raw_tail_tokens': raw_tail_len,
            'total_kv_slots': sink_len + comp_slots + raw_tail_len,
            'active_layers': len(self.active_set),
        }
        return new_cache, mean_rec, stats

    def save_adapter(self, path: str | Path, save_dtype: str = 'bf16'):
        """Save adapter weights as safetensors (`bf16` native by default, or `fp32`)."""
        path = Path(path)
        meta = {
            'format_version': '3',
            'n_layers': str(self.cfg.n_layers),
            'n_kv_heads': str(self.cfg.n_kv_heads),
            'head_dim': str(self.cfg.head_dim),
            'c1': str(self.cfg.c1),
            'c2': str(self.cfg.c2),
            'chunk_sizes': ','.join(map(str, self.cfg.chunk_sizes)),
            'r_expand': str(self.cfg.r_expand),
            'local_window': str(self.cfg.local_window),
            'keep_sink': str(self.cfg.keep_sink),
            'target_layers': '' if self.cfg.target_layers is None else ','.join(map(str, self.cfg.target_layers)),
            'rank': str(self.cfg.rank),
            'save_dtype': save_dtype,
        }
        out_dtype = torch.bfloat16 if save_dtype == 'bf16' else torch.float32
        save_file({k: v.detach().cpu().to(out_dtype) for k, v in self.state_dict().items()}, str(path), metadata=meta)

    @classmethod
    def load_adapter(cls, path: str | Path, device: str = 'cpu') -> 'PhotonPlug':
        import json
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device=device) as f:
            meta = f.metadata() or {}
            if meta.get('photon_format') == 'single-safetensors-v1':
                prefix = meta.get('photon_prefix', 'photon_plug.')
                acfg = json.loads(meta['photon_adapter_config'])
                tl = acfg.get('target_layers')
                cfg = PhotonPlugConfig(
                    n_layers=int(acfg['n_layers']),
                    n_kv_heads=int(acfg['n_kv_heads']),
                    head_dim=int(acfg['head_dim']),
                    chunk_sizes=tuple(int(x) for x in acfg['chunk_sizes']),
                    r_expand=int(acfg['r_expand']),
                    local_window=int(acfg['local_window']),
                    keep_sink=int(acfg['keep_sink']),
                    target_layers=None if tl is None else tuple(int(x) for x in tl),
                    rank=int(acfg.get('rank', 0)),
                )
                mod = cls(cfg).to(device)
                sd = _upgrade_legacy_state_dict({
                    k[len(prefix):]: f.get_tensor(k)
                    for k in f.keys()
                    if k.startswith(prefix)
                })
                mod.load_state_dict(sd)
                return mod

            tl_str = meta.get('target_layers', '')
            target_layers = tuple(int(x) for x in tl_str.split(',') if x) if tl_str else None
            cs_str = meta.get('chunk_sizes', '')
            chunk_sizes = tuple(int(x) for x in cs_str.split(',') if x) if cs_str else None
            cfg = PhotonPlugConfig(
                n_layers=int(meta['n_layers']),
                n_kv_heads=int(meta['n_kv_heads']),
                head_dim=int(meta['head_dim']),
                c1=int(meta['c1']),
                c2=int(meta['c2']),
                chunk_sizes=chunk_sizes,
                r_expand=int(meta['r_expand']),
                local_window=int(meta['local_window']),
                keep_sink=int(meta.get('keep_sink', '0')),
                target_layers=target_layers,
                rank=int(meta.get('rank', '0')),
            )
            mod = cls(cfg).to(device)
            sd = _upgrade_legacy_state_dict({k: f.get_tensor(k) for k in f.keys()})
            mod.load_state_dict(sd)
        return mod


@torch.no_grad()
def streaming_generate_photon(
    model,
    plug: PhotonPlug,
    input_ids: torch.Tensor,
    max_new_tokens: int = 32,
) -> tuple[torch.Tensor, dict]:
    """Greedy generation using PHOTON-Plug streaming KV compression with sink preservation."""
    device = input_ids.device
    B, T_prompt = input_ids.shape
    out = model(input_ids=input_ids, use_cache=True)
    cache, _, stats = plug.compress_cache(
        out.past_key_values, keep_tail=plug.cfg.local_window, keep_sink=plug.cfg.keep_sink
    )

    next_token = out.logits[:, -1:, :].argmax(dim=-1)
    generated = [next_token]
    true_pos = T_prompt
    first_active = plug.cfg.active_layers[0]
    sink_len = stats['sink_tokens']
    n_compressed_slots = stats['compressed_slots']
    block = plug.cfg.chunk_total
    window = plug.cfg.local_window

    for _ in range(max_new_tokens - 1):
        pos_ids = torch.full((B, 1), true_pos, dtype=torch.long, device=device)
        cur_kv_len = cache.layers[first_active].keys.shape[2]
        attn_mask = torch.ones((B, cur_kv_len + 1), dtype=torch.long, device=device)
        step_out = model(
            input_ids=next_token,
            past_key_values=cache,
            position_ids=pos_ids,
            attention_mask=attn_mask,
            use_cache=True,
        )
        cache = step_out.past_key_values
        next_token = step_out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_token)
        true_pos += 1

        prefix_slots = sink_len + n_compressed_slots
        raw_len = cache.layers[first_active].keys.shape[2] - prefix_slots
        if raw_len >= window + block:
            updated = make_like_cache(cache)
            for i in range(plug.cfg.n_layers):
                src_lay = cache.layers[i]
                k = src_lay.keys
                v = src_lay.values
                if i not in plug.active_set:
                    set_layer_kv(updated, i, k, v, src_layer=src_lay)
                    continue
                adapter = plug.adapters[str(i)]
                k_pre = k[:, :, :prefix_slots, :]
                v_pre = v[:, :, :prefix_slots, :]
                k_chunk = k[:, :, prefix_slots:prefix_slots + block, :]
                v_chunk = v[:, :, prefix_slots:prefix_slots + block, :]
                k_tail = k[:, :, prefix_slots + block:, :]
                v_tail = v[:, :, prefix_slots + block:, :]
                k_new, v_new, _ = adapter(k_chunk, v_chunk)
                set_layer_kv(
                    updated, i,
                    torch.cat([k_pre, k_new, k_tail], dim=2),
                    torch.cat([v_pre, v_new, v_tail], dim=2),
                )
            cache = updated
            n_compressed_slots += plug.cfg.r_expand

    final_kv = cache.layers[first_active].keys.shape[2]
    final_stats = {
        'prompt_tokens': T_prompt,
        'generated_tokens': len(generated),
        'total_true_tokens': true_pos,
        'final_kv_slots': final_kv,
        'sink_tokens': sink_len,
        'compressed_slots': n_compressed_slots,
        'raw_tail_slots': final_kv - sink_len - n_compressed_slots,
    }
    return torch.cat([input_ids] + generated, dim=1), final_stats
