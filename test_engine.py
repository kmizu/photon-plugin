"""Comprehensive unit tests for PhotonEngine (CPU, fast)."""
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine import PhotonEngine, export_photon_model, pack_kv_cpu, packed_pair_nbytes, unpack_kv_gpu
from photon_plug import PhotonPlug
from single_safetensors import export_single_safetensors


def _make_engine(offload_dtype='int8'):
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4)
    return PhotonEngine(model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16, offload_dtype=offload_dtype)


def test_short_prompt_bitwise_exact():
    engine = _make_engine()
    ids = engine.tok('Hello world, testing short prompt bypass.', return_tensors='pt')['input_ids']
    b_text, b_stats = engine.generate_baseline(ids, max_new_tokens=16)
    p_text, p_stats = engine.generate_photon(ids, max_new_tokens=16, use_restore=True)
    assert p_stats.mode == 'photon_bypass'
    assert b_text == p_text
    assert b_stats.generated_tokens == p_stats.generated_tokens


def test_int8_cpu_offload_and_k_eq_v_dedup():
    k = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 16, 64, dtype=torch.bfloat16)
    p_bf16 = pack_kv_cpu(k, v, 'bf16')
    p_int8 = pack_kv_cpu(k, v, 'int8')
    assert packed_pair_nbytes(p_int8) < packed_pair_nbytes(p_bf16) * 0.6
    rk, rv = unpack_kv_gpu(p_int8, torch.device('cpu'), torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(k.float().flatten(), rk.float().flatten(), dim=0).item()
    assert cos > 0.999, f'unexpected int8 cosine {cos}'

    # Exact k == v deduplication halves storage even in bf16
    p_dedup = pack_kv_cpu(k, k.clone(), 'bf16')
    assert p_dedup[1] is None
    assert packed_pair_nbytes(p_dedup) == packed_pair_nbytes(p_bf16) // 2


def test_chunked_prefill_and_all_offload_modes():
    engine_i8 = _make_engine(offload_dtype='int8')
    engine_bf = _make_engine(offload_dtype='bf16')
    engine_rc = _make_engine(offload_dtype='recompute')
    ids = torch.randint(100, 1000, (1, 160))
    _, stats_i8 = engine_i8.generate_photon(ids, max_new_tokens=20, use_restore=True)
    _, stats_bf = engine_bf.generate_photon(ids, max_new_tokens=20, use_restore=True)
    _, stats_rc = engine_rc.generate_photon(ids, max_new_tokens=20, use_restore=True)
    _, stats_c = engine_i8.generate_photon(ids, max_new_tokens=20, use_restore=False)
    assert stats_i8.status == 'ok' and stats_rc.status == 'ok' and stats_c.status == 'ok'
    assert stats_i8.offloaded_blocks >= 4
    assert stats_i8.restored_blocks == 2
    assert stats_i8.cpu_offload_mib < stats_bf.cpu_offload_mib * 0.6
    assert stats_rc.cpu_offload_mib == 0.0 and stats_rc.restored_blocks == 2
    assert stats_c.final_kv_slots < stats_i8.final_kv_slots < 160 + 20
    print(f'CPU offload RAM: bf16={stats_bf.cpu_offload_mib} MiB -> int8={stats_i8.cpu_offload_mib} MiB -> recompute={stats_rc.cpu_offload_mib} MiB')


def test_export_and_single_dir_load():
    engine = _make_engine()
    with tempfile.TemporaryDirectory() as td:
        ad_path = Path(td) / 'adapter.safetensors'
        engine.plug.save_adapter(ad_path)
        exp_dir = Path(td) / 'distilgpt2-photon'
        res = export_photon_model(
            model_id_or_dir='distilbert/distilgpt2',
            adapter_path=ad_path,
            out_dir=exp_dir,
            bundle_weights=True,
            chunk_size=32,
            restore_blocks=2,
            query_tail=16,
            offload_dtype='int8',
        )
        assert (exp_dir / 'photon_adapter.safetensors').exists()
        assert (exp_dir / 'photon_config.json').exists()
        assert (exp_dir / 'photon_manifest.json').exists()
        assert res['manifest']['bundled_weights'] is True

        # Load directly from single exported directory with zero extra args!
        loaded = PhotonEngine.from_pretrained(exp_dir, load_4bit=False, device='cpu')
        ids = torch.randint(100, 1000, (1, 128))
        text, stats = loaded.generate_photon(ids, max_new_tokens=10, use_restore=True)
        assert stats.status == 'ok' and stats.offload_dtype == 'int8'
        print('exported dir load OK:', stats.to_dict())


def test_single_safetensors_export_and_load():
    engine = _make_engine()
    with tempfile.TemporaryDirectory() as td:
        ad_path = Path(td) / 'adapter.safetensors'
        engine.plug.save_adapter(ad_path)
        single_dir = Path(td) / 'distilgpt2-single'
        res = export_single_safetensors(
            model_id_or_dir='distilbert/distilgpt2',
            adapter_path=ad_path,
            out_dir=single_dir,
            chunk_size=32,
            restore_blocks=2,
            query_tail=16,
            offload_dtype='int8',
        )
        # Verify ONLY ONE .safetensors file exists and NO separate photon_config/adapter files!
        st_files = list(single_dir.glob('*.safetensors'))
        assert len(st_files) == 1 and st_files[0].name == 'model.safetensors'
        assert not (single_dir / 'photon_adapter.safetensors').exists()
        assert not (single_dir / 'photon_config.json').exists()
        assert res['n_base_tensors'] > 0 and res['n_photon_tensors'] > 0

        loaded = PhotonEngine.from_pretrained(single_dir, load_4bit=False, device='cpu')
        ids = torch.randint(100, 1000, (1, 128))
        _, stats = loaded.generate_photon(ids, max_new_tokens=10, use_restore=True)
        assert stats.status == 'ok' and stats.offload_dtype == 'int8'
        print('SINGLE safetensors export & load OK:', res['n_base_tensors'], '+', res['n_photon_tensors'], 'tensors')


def test_low_rank_bf16_adapter_size_and_roundtrip():
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug_full = PhotonPlug.from_model_config(model.config, rank=0)
    plug_lr = PhotonPlug.from_model_config(model.config, rank=8)
    with tempfile.TemporaryDirectory() as td:
        p_full = Path(td) / 'full_fp32.safetensors'
        p_lr = Path(td) / 'lr_bf16.safetensors'
        plug_full.save_adapter(p_full, save_dtype='fp32')
        plug_lr.save_adapter(p_lr, save_dtype='bf16')
        sz_full = p_full.stat().st_size
        sz_lr = p_lr.stat().st_size
        assert sz_lr < sz_full * 0.25, f'expected >4x size reduction, got {sz_lr} vs {sz_full}'
        reloaded = PhotonPlug.load_adapter(p_lr, device='cpu')
        assert reloaded.cfg.rank == 8
        # Step-0 exact identity-like uniform mean pooling check
        x = torch.randn(1, 2, 32, model.config.n_embd // model.config.n_head)
        y, _ = reloaded.adapters['0'].k_comp(x)
        expected = x.view(1, 2, 2, 16, -1).mean(dim=3)
        assert torch.allclose(y.float(), expected.float(), atol=1e-2)
        print(f'Low-rank BF16 adapter OK: {sz_full/1e3:.1f} KB (full FP32) -> {sz_lr/1e3:.1f} KB (rank=8 BF16, {sz_full/sz_lr:.1f}x smaller)')


def test_pyramid_l2_l3_folding_and_coarse_to_fine_restore():
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4, rank=8)
    # Set small pyramid_mid_blocks=2 so 256 tokens triggers L2 -> L3 folding cleanly!
    eng_pyr = PhotonEngine(
        model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16,
        offload_dtype='recompute', pyramid=True, pyramid_mid_blocks=2, pyramid_l3_factor=4,
    )
    eng_flat = PhotonEngine(
        model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16,
        offload_dtype='recompute', pyramid=False,
    )
    ids = torch.randint(100, 1000, (1, 256))
    _, s_pyr = eng_pyr.generate_photon(ids, max_new_tokens=12, use_restore=True)
    _, s_flat = eng_flat.generate_photon(ids, max_new_tokens=12, use_restore=True)
    assert s_pyr.status == 'ok' and s_flat.status == 'ok'
    assert s_pyr.pyramid_l3_slots >= 2, f'expected L3 folding, got {s_pyr.pyramid_l3_slots}'
    assert s_flat.pyramid_l3_slots == 0
    assert s_pyr.cpu_offload_mib == 0.0
    print(
        f'Pyramid L2/L3 OK: L3={s_pyr.pyramid_l3_slots}, L2={s_pyr.pyramid_l2_slots} '
        f'(restored={s_pyr.restored_blocks} L2 blocks, KV -{s_pyr.kv_reduction_pct}%)'
    )


def test_multiturn_session_dynamic_purge_and_reroute():
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4, rank=8)
    eng = PhotonEngine(
        model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16,
        offload_dtype='recompute', pyramid=True, pyramid_mid_blocks=2,
    )
    session = eng.create_session(system_text='You are a helpful archive assistant.')
    doc = ' '.join([f'Record {i}: weather telemetry nominal in sector {i % 7}.' for i in range(40)])
    r1, s1 = session.chat(doc + ' Question: Summarize sector 0.', max_new_tokens=12)
    kv1 = session.base_cache.layers[0].keys.shape[2]
    r2, s2 = session.chat('Now what about sector 3?', max_new_tokens=12)
    kv2 = session.base_cache.layers[0].keys.shape[2]
    r3, s3 = session.chat('And finally sector 6?', max_new_tokens=12)
    assert session.turn_count == 3
    assert s1.status == 'ok' and s2.status == 'ok' and s3.status == 'ok'
    assert s3.kv_reduction_pct > 50.0, f'expected >50% KV reduction in multi-turn session, got {s3.kv_reduction_pct}%'
    assert s3.pyramid_l3_slots >= 2
    print(
        f'Multi-turn PhotonSession OK: turns={session.turn_count} total_tok={s3.prompt_tokens} '
        f'base_kv={s3.final_kv_slots} (-{s3.kv_reduction_pct}%) L3={s3.pyramid_l3_slots}'
    )


def test_cuda_static_cache_and_compiled_decode():
    if not torch.cuda.is_available():
        print('Skipping CUDA StaticCache test (no CUDA)')
        return
    tok = AutoTokenizer.from_pretrained('distilbert/distilgpt2')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained('distilbert/distilgpt2', dtype=torch.bfloat16).to('cuda').eval()
    plug = PhotonPlug.from_model_config(model.config, c1=4, c2=4, r_expand=1, local_window=16, keep_sink=4, rank=8)
    eng_sc = PhotonEngine(
        model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16,
        offload_dtype='recompute', use_static_cache=True, compile_decode=True,
    )
    eng_dyn = PhotonEngine(
        model, tok, plug, chunk_size=32, restore_blocks=2, query_tail=16,
        offload_dtype='recompute', use_static_cache=False, compile_decode=False,
    )
    ids = torch.randint(100, 1000, (1, 160), device='cuda')
    t_sc, s_sc = eng_sc.generate_photon(ids, max_new_tokens=12, use_restore=True)
    t_dyn, s_dyn = eng_dyn.generate_photon(ids, max_new_tokens=12, use_restore=True)
    assert s_sc.static_cache is True
    assert s_sc.compiled_decode is True
    assert t_sc == t_dyn, f'StaticCache+compile mismatch: {t_sc!r} vs {t_dyn!r}'
    print(f'CUDA StaticCache + torch.compile decode parity OK! (static={s_sc.static_cache}, compiled={s_sc.compiled_decode})')


if __name__ == '__main__':
    test_short_prompt_bitwise_exact()
    test_int8_cpu_offload_and_k_eq_v_dedup()
    test_chunked_prefill_and_all_offload_modes()
    test_export_and_single_dir_load()
    test_single_safetensors_export_and_load()
    test_low_rank_bf16_adapter_size_and_roundtrip()
    test_pyramid_l2_l3_folding_and_coarse_to_fine_restore()
    test_multiturn_session_dynamic_purge_and_reroute()
    test_cuda_static_cache_and_compiled_decode()
    print('ALL ENGINE TESTS PASSED')
