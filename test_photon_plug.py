"""Unit tests for PHOTON-Plug (CPU, fast)."""
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from photon_plug import PhotonPlug, PhotonPlugConfig, streaming_generate_photon


def test_compression_ratio_and_identity_init():
    cfg = PhotonPlugConfig(n_layers=2, n_kv_heads=4, head_dim=16, c1=4, c2=4, r_expand=1, local_window=8, keep_sink=4)
    plug = PhotonPlug(cfg)

    # 4 sink + 64 middle + 8 tail = 76 tokens -> 4 sink + 4 compressed + 8 raw = 16 slots
    cache = DynamicCache()
    k0 = torch.randn(1, 4, 76, 16)
    v0 = torch.randn(1, 4, 76, 16)
    cache.update(k0, v0, 0)
    cache.update(k0.clone(), v0.clone(), 1)

    comp, rec_loss, stats = plug.compress_cache(cache, keep_tail=8, keep_sink=4)
    assert stats['sink_tokens'] == 4
    assert stats['compressed_prefix_tokens'] == 64
    assert stats['compressed_slots'] == 4
    assert stats['raw_tail_tokens'] == 8
    assert stats['total_kv_slots'] == 16
    assert comp.layers[0].keys.shape == (1, 4, 16, 16)
    # Sink must be untouched
    assert torch.equal(comp.layers[0].keys[:, :, :4, :], k0[:, :, :4, :])
    # Middle at init == exact mean pooling over each 16-token block -> rec_loss ~ 0
    expected_mean = k0[:, :, 4:68, :].view(1, 4, 4, 16, 16).mean(dim=-2)
    assert torch.allclose(comp.layers[0].keys[:, :, 4:8, :], expected_mean, atol=1e-5)
    assert rec_loss.item() < 1e-5
    # Raw tail must be untouched
    assert torch.equal(comp.layers[0].keys[:, :, 8:, :], k0[:, :, 68:, :])


def test_hybrid_layer_passthrough():
    # Like Gemma-4: layer 0 sliding (untouched), layer 1 full_attention (compressed)
    cfg = PhotonPlugConfig(
        n_layers=2, n_kv_heads=1, head_dim=16, c1=4, c2=4, r_expand=1,
        local_window=8, keep_sink=4, target_layers=(1,),
    )
    plug = PhotonPlug(cfg)
    cache = DynamicCache()
    k_slide = torch.randn(1, 8, 76, 8)
    v_slide = torch.randn(1, 8, 76, 8)
    k_full = torch.randn(1, 1, 76, 16)
    v_full = torch.randn(1, 1, 76, 16)
    cache.update(k_slide, v_slide, 0)
    cache.update(k_full, v_full, 1)

    comp, _, stats = plug.compress_cache(cache, keep_tail=8, keep_sink=4)
    assert comp.layers[0].keys.shape == (1, 8, 76, 8)
    assert torch.equal(comp.layers[0].keys, k_slide)
    assert comp.layers[1].keys.shape == (1, 1, 16, 16)
    assert stats['active_layers'] == 1


def test_save_and_load_safetensors():
    cfg = PhotonPlugConfig(
        n_layers=4, n_kv_heads=4, head_dim=16, c1=4, c2=4, r_expand=2,
        local_window=16, keep_sink=4, target_layers=(1, 3),
    )
    plug = PhotonPlug(cfg)
    with torch.no_grad():
        for p in plug.parameters():
            p.normal_(0, 0.05)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'adapter_fp32.safetensors'
        plug.save_adapter(p, save_dtype='fp32')
        loaded = PhotonPlug.load_adapter(p)
        assert loaded.cfg == plug.cfg
        x = torch.randn(1, 4, 32, 16)
        y1, _ = plug.adapters['1'].k_comp(x)
        y2, _ = loaded.adapters['1'].k_comp(x)
        assert torch.allclose(y1, y2, atol=1e-6)

        p_bf = Path(td) / 'adapter_bf16.safetensors'
        plug.save_adapter(p_bf, save_dtype='bf16')
        loaded_bf = PhotonPlug.load_adapter(p_bf)
        y3, _ = loaded_bf.adapters['1'].k_comp(x)
        assert torch.allclose(y1, y3, atol=2e-2)
        assert p_bf.stat().st_size < p.stat().st_size * 0.6


def test_streaming_generate_with_distilgpt2():
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4)
    # 68 prompt tokens -> 4 sink + 48 compressed to 3 slots + 16 raw = 23 slots
    # Generate 24 new tokens -> raw overflows 16+16=32, triggers 1 streaming flush!
    inp = torch.randint(100, 1000, (1, 68))
    out_ids, stats = streaming_generate_photon(model, plug, inp, max_new_tokens=24)
    assert out_ids.shape == (1, 68 + 24)
    assert stats['sink_tokens'] == 4
    assert stats['compressed_slots'] == 4  # 3 from prefill + 1 from streaming flush
    assert stats['final_kv_slots'] < 68 + 24
    print('streaming stats:', stats)


def test_l3_64x_hierarchy_and_save_load():
    cfg = PhotonPlugConfig(
        n_layers=2, n_kv_heads=2, head_dim=16, chunk_sizes=(4, 4, 4), r_expand=1,
        local_window=8, keep_sink=4,
    )
    assert cfg.chunk_total == 64
    assert cfg.compression_ratio == 64.0
    plug = PhotonPlug(cfg)

    # 4 sink + 128 middle (2 blocks of 64) + 8 tail = 140 tokens -> 4 + 2 + 8 = 14 slots!
    cache = DynamicCache()
    k0 = torch.randn(1, 2, 140, 16)
    v0 = torch.randn(1, 2, 140, 16)
    cache.update(k0, v0, 0)
    cache.update(k0.clone(), v0.clone(), 1)

    comp, rec_loss, stats = plug.compress_cache(cache, keep_tail=8, keep_sink=4)
    assert stats['compressed_slots'] == 2
    assert stats['total_kv_slots'] == 14
    assert rec_loss.item() < 1e-5
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / 'l3.safetensors'
        plug.save_adapter(p)
        loaded = PhotonPlug.load_adapter(p)
        assert loaded.cfg.chunk_sizes == (4, 4, 4)
        assert loaded.cfg.chunk_total == 64


if __name__ == '__main__':
    test_compression_ratio_and_identity_init()
    test_hybrid_layer_passthrough()
    test_save_and_load_safetensors()
    test_l3_64x_hierarchy_and_save_load()
    test_streaming_generate_with_distilgpt2()
    print('ALL TESTS PASSED')
