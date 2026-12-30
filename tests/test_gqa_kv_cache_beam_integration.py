"""End-to-end integration tests for GQA/MQA + KV-cache + deterministic beam search.

Verifies semantic compatibility across PR #172 (GQA/MQA + conversion),
PR #177 (mutable & persistent KV caches + branchable beam), and PR #179
(deterministic beam tie-breaking).
"""

import numpy as np
import pytest

from nn import (
    GPT,
    GPTKVCache,
    GroupedQueryAttention,
    KVCacheBuffer,
    PersistentGPTKVCache,
    RotaryEmbedding,
    beam_generate,
    beam_generate_gpt_with_kv_cache,
    beam_generate_gpt_with_persistent_kv_cache,
    convert_gpt_checkpoint_kv_heads,
    convert_gpt_kv_heads,
    fork_gpt_kv_cache,
    fork_persistent_gpt_kv_cache,
    generate_gpt_with_kv_cache,
    infer_gpt_with_kv_cache,
    infer_gpt_with_persistent_kv_cache,
    infer_with_kv_buffer,
)


def _make_gpt(seed, *, num_kv_heads, pos_encoding="rope", norm="rmsnorm", ffn="swiglu", context_len=8):
    np.random.seed(seed)
    return GPT(
        vocab_size=19,
        context_len=context_len,
        d_model=16,
        num_heads=4,
        num_kv_heads=num_kv_heads,
        d_ff=32,
        num_layers=2,
        dropout=0.0,
        norm=norm,
        pos_encoding=pos_encoding,
        ffn=ffn,
    )


@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
@pytest.mark.parametrize("pos_encoding", ["learned", "rope"])
def test_gqa_mqa_compact_storage_and_numerical_parity(num_kv_heads, pos_encoding):
    model = _make_gpt(2101 + num_kv_heads, num_kv_heads=num_kv_heads, pos_encoding=pos_encoding)
    prompt = np.array([[1, 4, 2]], dtype=np.int64)
    step1 = np.array([[7]], dtype=np.int64)
    step2 = np.array([[3, 5]], dtype=np.int64)
    full = np.concatenate([prompt, step1, step2], axis=1)

    # 1. Reference uncached full forward & legacy dict cache
    ref_logits, ref_cache = model.infer(full)
    dict_p, dict_cache = model.infer(prompt)
    dict_s1, dict_cache = model.infer(step1, dict_cache)
    dict_s2, dict_cache = model.infer(step2, dict_cache)

    # 2. Mutable preallocated GPTKVCache
    mut_cache = GPTKVCache(model)
    mut_p, _ = infer_gpt_with_kv_cache(model, prompt, mut_cache)
    mut_s1, _ = infer_gpt_with_kv_cache(model, step1, mut_cache)
    mut_s2, _ = infer_gpt_with_kv_cache(model, step2, mut_cache)

    # 3. Persistent shared-prefix PersistentGPTKVCache
    per_cache = PersistentGPTKVCache(model)
    per_p, _ = infer_gpt_with_persistent_kv_cache(model, prompt, per_cache)
    per_s1, _ = infer_gpt_with_persistent_kv_cache(model, step1, per_cache)
    per_s2, _ = infer_gpt_with_persistent_kv_cache(model, step2, per_cache)

    np.testing.assert_allclose(dict_p, ref_logits[:, :3], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mut_p, ref_logits[:, :3], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(per_p, ref_logits[:, :3], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mut_s1, dict_s1, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(per_s1, dict_s1, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(mut_s2, dict_s2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(per_s2, dict_s2, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(per_s2, ref_logits[:, 4:], atol=1e-12, rtol=1e-12)

    # Verify compact num_kv_heads storage in both mutable and persistent caches
    mut_snap = mut_cache.snapshot()
    per_snap = per_cache.snapshot()
    head_dim = model.d_model // model.num_heads
    expected_shape = (1, num_kv_heads, full.shape[1], head_dim)
    for layer_idx in range(model.num_layers):
        assert mut_snap[layer_idx]["k"].shape == expected_shape
        assert mut_snap[layer_idx]["v"].shape == expected_shape
        assert per_snap[layer_idx]["k"].shape == expected_shape
        assert per_snap[layer_idx]["v"].shape == expected_shape
        np.testing.assert_allclose(mut_snap[layer_idx]["k"], ref_cache[layer_idx]["k"], atol=1e-12)
        np.testing.assert_allclose(per_snap[layer_idx]["k"], ref_cache[layer_idx]["k"], atol=1e-12)
        np.testing.assert_allclose(per_snap[layer_idx]["v"], ref_cache[layer_idx]["v"], atol=1e-12)

    # Verify memory bytes scale strictly with num_kv_heads, not num_heads
    expected_live_bytes = model.num_layers * 2 * (1 * num_kv_heads * full.shape[1] * head_dim * 8)
    expected_mut_storage = model.num_layers * 2 * (1 * num_kv_heads * model.context_len * head_dim * 8)
    assert mut_cache.live_nbytes == expected_live_bytes
    assert per_cache.live_nbytes == expected_live_bytes
    assert mut_cache.storage_nbytes == expected_mut_storage


@pytest.mark.parametrize("num_kv_heads", [2, 1])
def test_gqa_buffered_attention_direct_and_rollback(num_kv_heads):
    np.random.seed(2110 + num_kv_heads)
    rope = RotaryEmbedding(4, 8)
    attn = GroupedQueryAttention(16, num_query_heads=4, num_kv_heads=num_kv_heads, rope=rope)
    buf = KVCacheBuffer(6)

    x1 = np.random.randn(2, 3, 16)
    x2 = np.random.randn(2, 2, 16)
    pos1 = np.array([[[0, 1, 2]], [[0, 0, 1]]], dtype=np.int64)
    pos2 = np.array([[[3, 4]], [[2, 3]]], dtype=np.int64)

    ref1, ref_c = attn.infer(x1, positions=pos1)
    ref2, ref_c = attn.infer(x2, cache=ref_c, positions=pos2)

    out1, live1 = infer_with_kv_buffer(attn, x1, buf, positions=pos1)
    assert live1["k"].shape == (2, num_kv_heads, 3, 4)
    out2, live2 = infer_with_kv_buffer(attn, x2, buf, positions=pos2)
    assert live2["k"].shape == (2, num_kv_heads, 5, 4)
    np.testing.assert_allclose(out1, ref1, atol=1e-12)
    np.testing.assert_allclose(out2, ref2, atol=1e-12)

    # Transaction rollback on bad key_bias preserves length=5
    before = buf.snapshot()
    with pytest.raises(ValueError, match="does not broadcast"):
        infer_with_kv_buffer(attn, np.random.randn(2, 1, 16), buf, key_bias=np.zeros((9, 9)))
    assert buf.length == 5
    np.testing.assert_array_equal(buf.snapshot()["k"], before["k"])


@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_gqa_mqa_left_padding_rope_window_crop_and_beam_parity(num_kv_heads):
    model = _make_gpt(2120 + num_kv_heads, num_kv_heads=num_kv_heads, pos_encoding="rope", context_len=5)
    prompt = np.array([[0, 0, 3, 5]], dtype=np.int64)
    mask = np.array([[0, 0, 1, 1]], dtype=np.int64)
    # Generate 4 tokens so window (context_len=5) must crop and re-prefill
    max_new_tokens = 4

    # Greedy generation parity
    ref_greedy = model.generate(prompt, max_new_tokens, strategy="greedy", attention_mask=mask, use_cache=False)
    mut_greedy, _ = generate_gpt_with_kv_cache(model, prompt, max_new_tokens, strategy="greedy", attention_mask=mask)
    np.testing.assert_array_equal(mut_greedy, ref_greedy)

    # Beam search parity across ordinary uncached, ordinary cached, mutable cache, and persistent cache
    beam_uncached = beam_generate(model, prompt, max_new_tokens, beam_width=3, attention_mask=mask, use_cache=False)
    beam_cached = beam_generate(model, prompt, max_new_tokens, beam_width=3, attention_mask=mask, use_cache=True)
    beam_mut, mut_cache = beam_generate_gpt_with_kv_cache(model, prompt, max_new_tokens, beam_width=3, attention_mask=mask)
    beam_per, per_cache = beam_generate_gpt_with_persistent_kv_cache(model, prompt, max_new_tokens, beam_width=3, attention_mask=mask)

    np.testing.assert_array_equal(beam_cached, beam_uncached)
    np.testing.assert_array_equal(beam_mut, beam_uncached)
    np.testing.assert_array_equal(beam_per, beam_uncached)
    assert mut_cache.length <= model.context_len
    assert per_cache.length <= model.context_len
    assert mut_cache.snapshot()[0]["k"].shape[1] == num_kv_heads
    assert per_cache.snapshot()[0]["k"].shape[1] == num_kv_heads


@pytest.mark.parametrize("num_kv_heads", [2, 1])
def test_gqa_fork_isolation_mutable_and_persistent(num_kv_heads):
    model = _make_gpt(2130 + num_kv_heads, num_kv_heads=num_kv_heads, pos_encoding="rope", context_len=8)
    prefix = np.array([[2, 4, 6]], dtype=np.int64)

    # Mutable fork isolation
    m_parent = GPTKVCache(model)
    infer_gpt_with_kv_cache(model, prefix, m_parent)
    m_snap0 = m_parent.snapshot()
    m_c1 = fork_gpt_kv_cache(m_parent)
    m_c2 = fork_gpt_kv_cache(m_parent)
    l1, _ = infer_gpt_with_kv_cache(model, np.array([[1]], dtype=np.int64), m_c1)
    l2, _ = infer_gpt_with_kv_cache(model, np.array([[9]], dtype=np.int64), m_c2)
    assert m_parent.length == 3
    np.testing.assert_array_equal(m_parent.snapshot()[0]["k"], m_snap0[0]["k"])
    assert not np.allclose(l1, l2)

    # Persistent fork isolation + shared ancestor reference identity
    p_parent = PersistentGPTKVCache(model)
    infer_gpt_with_persistent_kv_cache(model, prefix, p_parent)
    p_head0 = p_parent._layers[0].head
    p_c1 = fork_persistent_gpt_kv_cache(p_parent)
    p_c2 = fork_persistent_gpt_kv_cache(p_parent)
    pl1, _ = infer_gpt_with_persistent_kv_cache(model, np.array([[1]], dtype=np.int64), p_c1)
    pl2, _ = infer_gpt_with_persistent_kv_cache(model, np.array([[9]], dtype=np.int64), p_c2)
    assert p_parent.length == 3
    assert p_c1._layers[0].head.prev is p_head0
    assert p_c2._layers[0].head.prev is p_head0
    assert p_head0.key.shape[1] == num_kv_heads
    np.testing.assert_allclose(pl1, l1, atol=1e-12)
    np.testing.assert_allclose(pl2, l2, atol=1e-12)


@pytest.mark.parametrize("num_kv_heads", [4, 2, 1])
def test_deterministic_beam_tie_breaking_parity_across_all_paths(num_kv_heads):
    model = _make_gpt(2140 + num_kv_heads, num_kv_heads=num_kv_heads, pos_encoding="learned", context_len=8)
    # Zero LM head / token embedding weights so every candidate token ties with identical logits=0.0
    model.token_emb.weight.data.fill(0.0)
    prompt = np.array([[0, 1]], dtype=np.int64)

    for bw in (1, 2, 3, 5):
        seq_legacy = model.generate_beam(prompt, 3, beam_width=bw)
        seq_ord_unc = beam_generate(model, prompt, 3, beam_width=bw, use_cache=False)
        seq_ord_cac = beam_generate(model, prompt, 3, beam_width=bw, use_cache=True)
        seq_mut, _ = beam_generate_gpt_with_kv_cache(model, prompt, 3, beam_width=bw)
        seq_per, _ = beam_generate_gpt_with_persistent_kv_cache(model, prompt, 3, beam_width=bw)

        expected_tail = [model.vocab_size - 1] * 3
        assert seq_legacy[0, -3:].tolist() == expected_tail
        np.testing.assert_array_equal(seq_ord_unc, seq_legacy)
        np.testing.assert_array_equal(seq_ord_cac, seq_legacy)
        np.testing.assert_array_equal(seq_mut, seq_legacy)
        np.testing.assert_array_equal(seq_per, seq_legacy)


def test_checkpoint_conversion_mha_to_gqa_and_mqa_with_caches():
    mha = _make_gpt(2150, num_kv_heads=4, pos_encoding="rope", context_len=8)
    gqa = convert_gpt_kv_heads(mha, 2)
    mqa = convert_gpt_kv_heads(mha, 1)

    ckpt = {
        "version": 1,
        "step": 0,
        "model": mha.state_dict(),
        "optimizer": None,
        "optimizer_type": None,
        "scheduler": None,
        "rng_state": np.random.get_state(),
        "metadata": {"model_config": mha.config()},
    }
    ckpt_gqa = convert_gpt_checkpoint_kv_heads(ckpt, 2)
    restored_gqa = GPT(**ckpt_gqa["metadata"]["model_config"])
    restored_gqa.load_state_dict(ckpt_gqa["model"])

    prompt = np.array([[1, 2, 3]], dtype=np.int64)
    for model, expected_hkv in ((gqa, 2), (restored_gqa, 2), (mqa, 1)):
        ref_seq = beam_generate(model, prompt, 3, beam_width=2, use_cache=False)
        mut_seq, mut_cache = beam_generate_gpt_with_kv_cache(model, prompt, 3, beam_width=2)
        per_seq, per_cache = beam_generate_gpt_with_persistent_kv_cache(model, prompt, 3, beam_width=2)
        np.testing.assert_array_equal(mut_seq, ref_seq)
        np.testing.assert_array_equal(per_seq, ref_seq)
        assert mut_cache.snapshot()[0]["k"].shape[1] == expected_hkv
        assert per_cache.snapshot()[0]["k"].shape[1] == expected_hkv

    # In-memory conversion and checkpoint conversion match exactly
    l_mem, _ = infer_gpt_with_persistent_kv_cache(gqa, prompt, PersistentGPTKVCache(gqa))
    l_chk, _ = infer_gpt_with_persistent_kv_cache(restored_gqa, prompt, PersistentGPTKVCache(restored_gqa))
    np.testing.assert_allclose(l_mem, l_chk, atol=1e-12)
