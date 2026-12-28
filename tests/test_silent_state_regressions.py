"""Regression tests for four conditions that previously corrupted state silently.

1. Checkpoint conversion must deep-snapshot NumPy object arrays in metadata.
2. Two generations must not share one empty GPTKVCache at the same time.
3. Masked NaN values must not pass KV-cache finite-value validation.
4. Read-only KV-cache views must not be convertible back into writable aliases.
"""

import threading

import numpy as np
import pytest

import nn.gpt_kv_cache as gpt_kv_cache_module
from engine.checkpoint import CHECKPOINT_VERSION
from nn import (
    GPT,
    GPTKVCache,
    KVCacheBuffer,
    convert_gpt_checkpoint_kv_heads,
    generate_gpt_with_kv_cache,
)


# ---------------------------------------------------------------------------
# 1. object-array metadata snapshot


def _checkpoint_with_object_metadata():
    np.random.seed(2601)
    model = GPT(
        vocab_size=13,
        context_len=4,
        d_model=8,
        num_heads=4,
        d_ff=16,
        num_layers=1,
        dropout=0.0,
    )
    blob = np.empty(3, dtype=object)
    blob[0] = np.array([1.0, 2.0])
    blob[1] = {"inner": np.array([3.0])}
    blob[2] = [np.array([4.0])]
    checkpoint = {
        "format_version": CHECKPOINT_VERSION,
        "model": model.state_dict(),
        "metadata": {"model_config": model.config(), "blob": blob},
    }
    return checkpoint, blob


@pytest.mark.parametrize("kv_heads", [4, 2])
def test_checkpoint_conversion_detaches_object_array_metadata(kv_heads):
    checkpoint, blob = _checkpoint_with_object_metadata()

    converted = convert_gpt_checkpoint_kv_heads(checkpoint, kv_heads)
    copied = converted["metadata"]["blob"]

    assert copied is not blob
    assert copied.dtype == object and copied.shape == blob.shape
    assert copied[0] is not blob[0]
    assert copied[1] is not blob[1]
    assert copied[1]["inner"] is not blob[1]["inner"]
    assert copied[2] is not blob[2]
    assert copied[2][0] is not blob[2][0]

    blob[0][0] = 99.0
    blob[1]["inner"][0] = 99.0
    blob[2][0][0] = 99.0
    blob[2].append("late")

    np.testing.assert_array_equal(copied[0], [1.0, 2.0])
    np.testing.assert_array_equal(copied[1]["inner"], [3.0])
    assert len(copied[2]) == 1
    np.testing.assert_array_equal(copied[2][0], [4.0])


def test_checkpoint_conversion_rejects_self_referential_object_array():
    checkpoint, blob = _checkpoint_with_object_metadata()
    blob[2] = blob

    with pytest.raises(ValueError, match="cyclic"):
        convert_gpt_checkpoint_kv_heads(checkpoint, 4)


# ---------------------------------------------------------------------------
# 2. concurrent generations sharing one empty GPTKVCache


def _gpt():
    np.random.seed(2602)
    return GPT(
        vocab_size=17,
        context_len=8,
        d_model=8,
        num_heads=2,
        d_ff=16,
        num_layers=2,
        dropout=0.0,
    )


def test_concurrent_generations_cannot_share_one_empty_cache(monkeypatch):
    model = _gpt()
    prompts = {
        "a": np.array([[1, 2, 3]], dtype=np.int64),
        "b": np.array([[4, 5, 6]], dtype=np.int64),
    }
    expected = {
        name: generate_gpt_with_kv_cache(model, prompt, 1, strategy="greedy")[0]
        for name, prompt in prompts.items()
    }

    cache = GPTKVCache(model)
    real_infer = gpt_kv_cache_module.infer_gpt_with_kv_cache
    both_checked = threading.Barrier(2)
    a_first_done = threading.Event()
    entered = set()
    entered_guard = threading.Lock()
    first_call_length = {}

    def gated_infer(model_arg, idx, cache_arg, **kwargs):
        name = threading.current_thread().name
        with entered_guard:
            first = name not in entered
            entered.add(name)
        if not first:
            return real_infer(model_arg, idx, cache_arg, **kwargs)
        # Old behaviour: both generations pass the empty-cache entry check and reach
        # this point together. Fixed behaviour: the second generation is still
        # waiting for the cache, so the barrier times out instead.
        try:
            both_checked.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass
        if name == "b":
            a_first_done.wait(timeout=2.0)
        first_call_length[name] = cache_arg.length
        try:
            return real_infer(model_arg, idx, cache_arg, **kwargs)
        finally:
            if name == "a":
                a_first_done.set()

    monkeypatch.setattr(gpt_kv_cache_module, "infer_gpt_with_kv_cache", gated_infer)

    results = {}
    errors = {}

    def worker(name):
        try:
            results[name] = generate_gpt_with_kv_cache(
                model, prompts[name], 1, strategy="greedy", cache=cache
            )[0]
        except BaseException as exc:  # recorded for assertions below
            errors[name] = exc

    threads = [threading.Thread(target=worker, args=(n,), name=n) for n in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)

    assert not any(thread.is_alive() for thread in threads)
    # A generation must never begin its prompt pass on another generation's tokens.
    assert all(length == 0 for length in first_call_length.values()), first_call_length
    assert results, errors
    for name, tokens in results.items():
        np.testing.assert_array_equal(tokens, expected[name])
    for exc in errors.values():
        assert isinstance(exc, ValueError)
        assert "must be empty" in str(exc)
    assert len(results) + len(errors) == 2


def test_generation_holds_cache_against_direct_inference_interleaving(monkeypatch):
    model = _gpt()
    cache = GPTKVCache(model)
    prompt = np.array([[1, 2]], dtype=np.int64)
    expected = generate_gpt_with_kv_cache(model, prompt, 3, strategy="greedy")[0]

    real_infer = gpt_kv_cache_module.infer_gpt_with_kv_cache
    first_step_done = threading.Event()
    intruder_finished = threading.Event()
    entry_lengths = []

    def observed(model_arg, idx, cache_arg, **kwargs):
        entry_lengths.append(cache_arg.length)
        result = real_infer(model_arg, idx, cache_arg, **kwargs)
        if len(entry_lengths) == 1:
            first_step_done.set()
            # Give an outside caller a chance to append between decode steps.
            intruder_finished.wait(timeout=0.5)
        return result

    monkeypatch.setattr(gpt_kv_cache_module, "infer_gpt_with_kv_cache", observed)
    outcome = {}

    def generator():
        outcome["tokens"] = generate_gpt_with_kv_cache(
            model, prompt, 3, strategy="greedy", cache=cache
        )[0]

    def intruder():
        assert first_step_done.wait(timeout=5.0)
        try:
            real_infer(model, np.array([[9]], dtype=np.int64), cache)
            outcome["intruder"] = "appended"
        except BaseException as exc:
            outcome["intruder"] = exc
        finally:
            intruder_finished.set()

    gen = threading.Thread(target=generator)
    other = threading.Thread(target=intruder)
    gen.start()
    other.start()
    gen.join(timeout=15.0)
    other.join(timeout=15.0)

    assert not gen.is_alive() and not other.is_alive()
    # Prompt pass starts empty, then each decode step sees only this generation's
    # own tokens; an outside append in between would show up here.
    assert entry_lengths == [0, 2, 3], entry_lengths
    np.testing.assert_array_equal(outcome["tokens"], expected)


# ---------------------------------------------------------------------------
# 3. masked NaN values


def _chunk(time=1, value=1.0):
    return np.full((1, 2, time, 3), value, dtype=np.float64)


def test_masked_nan_cannot_enter_uninitialized_cache():
    cache = KVCacheBuffer(4)
    key = np.ma.array(_chunk(), mask=False)
    key.data[0, 0, 0, 0] = np.nan
    key.mask = np.zeros(key.shape, dtype=bool)
    key.mask[0, 0, 0, 0] = True

    with pytest.raises((TypeError, ValueError)):
        cache.append(key, _chunk())
    assert not cache.initialized


def test_masked_nan_cannot_enter_initialized_cache():
    cache = KVCacheBuffer(4)
    cache.append(_chunk(value=1.0), _chunk(value=2.0))
    before = cache.snapshot()

    value = np.ma.array(_chunk(value=5.0), mask=np.zeros((1, 2, 1, 3), dtype=bool))
    value.data[0, 1, 0, 2] = np.nan
    value.mask[0, 1, 0, 2] = True

    with pytest.raises((TypeError, ValueError)):
        cache.append(_chunk(value=3.0), value)
    after = cache.snapshot()
    assert cache.length == 1
    np.testing.assert_array_equal(after["k"], before["k"])
    np.testing.assert_array_equal(after["v"], before["v"])
    assert np.isfinite(after["v"]).all()


# ---------------------------------------------------------------------------
# 4. read-only views cannot be made writable


def _ndarray_chain(array):
    while isinstance(array, np.ndarray):
        yield array
        array = array.base


def test_view_cannot_be_flipped_writable_to_bypass_append_validation():
    cache = KVCacheBuffer(4)
    cache.append(_chunk(value=1.0), _chunk(value=2.0))
    view = cache.view()

    for name in ("k", "v"):
        for array in _ndarray_chain(view[name]):
            with pytest.raises(ValueError):
                array.flags.writeable = True

    with pytest.raises(ValueError):
        view["k"][...] = np.nan
    snapshot = cache.snapshot()
    np.testing.assert_array_equal(snapshot["k"], _chunk(value=1.0))
    np.testing.assert_array_equal(snapshot["v"], _chunk(value=2.0))


def test_append_return_view_is_also_locked_and_still_live():
    cache = KVCacheBuffer(4)
    returned = cache.append(_chunk(value=1.0), _chunk(value=2.0))
    for name in ("k", "v"):
        for array in _ndarray_chain(returned[name]):
            with pytest.raises(ValueError):
                array.flags.writeable = True
    # Views stay live aliases of the buffer storage, as documented.
    assert np.shares_memory(returned["k"], cache._k_storage)
    assert np.shares_memory(returned["v"], cache._v_storage)
    cache.append(_chunk(value=7.0), _chunk(value=8.0))
    np.testing.assert_array_equal(cache.view()["k"][..., 1:, :], _chunk(value=7.0))


def test_view_of_zero_batch_cache_is_locked():
    cache = KVCacheBuffer(3)
    empty = np.zeros((0, 2, 1, 3), dtype=np.float32)
    view = cache.append(empty, empty)
    assert view["k"].shape == (0, 2, 1, 3)
    for array in _ndarray_chain(view["k"]):
        with pytest.raises(ValueError):
            array.flags.writeable = True


# ---------------------------------------------------------------------------
# Follow-up regressions from the independent review of the first fix


def test_checkpoint_conversion_detaches_structured_scalar_object_field():
    checkpoint, blob = _checkpoint_with_object_metadata()
    payload = np.array([5.0])
    records = np.zeros(1, dtype=[("payload", object)])
    records[0] = (payload,)
    blob[2] = records[0]
    assert blob[2]["payload"] is payload

    converted = convert_gpt_checkpoint_kv_heads(checkpoint, 4)
    copied = converted["metadata"]["blob"][2]["payload"]
    assert copied is not payload
    payload[0] = 99.0
    np.testing.assert_array_equal(copied, [5.0])


def test_checkpoint_conversion_preserves_and_detaches_masked_metadata():
    checkpoint, _ = _checkpoint_with_object_metadata()
    masked = np.ma.array([10.0, 20.0], mask=[False, True], fill_value=-1.0)
    checkpoint["metadata"]["masked"] = masked

    converted = convert_gpt_checkpoint_kv_heads(checkpoint, 4)
    copied = converted["metadata"]["masked"]
    assert isinstance(copied, np.ma.MaskedArray)
    np.testing.assert_array_equal(np.ma.getmaskarray(copied), [False, True])
    assert copied.fill_value == -1.0

    masked.mask[0] = True
    np.ma.getdata(masked)[0] = 0.0
    np.testing.assert_array_equal(np.ma.getmaskarray(copied), [False, True])
    assert np.ma.getdata(copied)[0] == 10.0


def test_view_base_chain_exposes_no_public_writable_storage():
    cache = KVCacheBuffer(2)
    view = cache.append(_chunk(value=1.0), _chunk(value=2.0))
    for name in ("k", "v"):
        terminal = view[name]
        while isinstance(terminal, np.ndarray):
            terminal = terminal.base
        assert not isinstance(terminal, memoryview)
        for attribute in dir(terminal):
            if attribute.startswith("_"):
                continue
            assert not isinstance(
                getattr(terminal, attribute), (np.ndarray, memoryview, bytearray)
            ), attribute
        assert memoryview(view[name]).readonly


class _DecoyArray(np.ndarray):
    """Subclass whose ``view`` hides the real data from a validator."""

    def view(self, *args, **kwargs):
        return np.zeros(self.shape, dtype=np.float64)


def test_ndarray_subclass_cannot_hide_nan_from_cache_validation():
    cache = KVCacheBuffer(2)
    key = np.full((1, 2, 1, 3), np.nan).view(_DecoyArray)
    with pytest.raises(ValueError):
        cache.append(key, _chunk())
    assert not cache.initialized


def test_persistent_layer_rejects_masked_nan():
    from nn.persistent_kv_cache import _PersistentLayerCache

    layer = _PersistentLayerCache(2)
    key = np.ma.array(np.array([[1.0, np.nan]]), mask=[[False, True]])
    with pytest.raises((TypeError, ValueError)):
        layer.append(key, np.ones((1, 2)))
    assert layer.length == 0


def _tokens(*values):
    return np.array([list(values)], dtype=np.int64)


def test_gpt_kv_cache_rejects_mask_that_changes_cached_key_visibility():
    from nn import fork_gpt_kv_cache, infer_gpt_with_kv_cache

    model = _gpt()
    cache = GPTKVCache(model)
    infer_gpt_with_kv_cache(
        model, _tokens(1, 2), cache, attention_mask=np.array([[True, True]])
    )
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_kv_cache(
            model, _tokens(3), cache, attention_mask=np.array([[False, True, True]])
        )
    assert cache.length == 2

    child = fork_gpt_kv_cache(cache)
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_kv_cache(
            model, _tokens(3), child, attention_mask=np.array([[False, True, True]])
        )
    assert child.length == 2

    infer_gpt_with_kv_cache(
        model, _tokens(3), cache, attention_mask=np.array([[True, True, True]])
    )
    assert cache.length == 3
    infer_gpt_with_kv_cache(model, _tokens(4), cache)
    assert cache.length == 4

    padded = GPTKVCache(model)
    infer_gpt_with_kv_cache(
        model, _tokens(1, 2), padded, attention_mask=np.array([[False, True]])
    )
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_kv_cache(model, _tokens(3), padded)
    padded.truncate(1)
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_kv_cache(
            model, _tokens(3), padded, attention_mask=np.array([[True, True]])
        )
    infer_gpt_with_kv_cache(
        model, _tokens(3), padded, attention_mask=np.array([[False, True]])
    )
    assert padded.length == 2


def test_persistent_cache_rejects_mask_that_changes_cached_key_visibility():
    from nn import PersistentGPTKVCache, infer_gpt_with_persistent_kv_cache

    model = _gpt()
    cache = PersistentGPTKVCache(model)
    infer_gpt_with_persistent_kv_cache(
        model, _tokens(1, 2), cache, attention_mask=np.array([[True, True]])
    )
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_persistent_kv_cache(
            model, _tokens(3), cache, attention_mask=np.array([[False, True, True]])
        )
    assert cache.length == 2
    child = cache.fork()
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_persistent_kv_cache(
            model, _tokens(3), child, attention_mask=np.array([[False, True, True]])
        )
    infer_gpt_with_persistent_kv_cache(model, _tokens(3), child)
    assert child.length == 3


def test_training_adapters_do_not_overlap_and_main_resolves_trusted_reader(monkeypatch):
    import sys

    import train
    import training_cli

    monkeypatch.setattr(sys, "argv", ["tiny-train"])
    monkeypatch.setattr(train, "read_checkpoint", lambda path: {"marker": "trusted"})
    monkeypatch.setattr(training_cli, "read_safe_checkpoint", lambda path: {"marker": "safe"})

    safe_entered = threading.Event()
    release_safe = threading.Event()
    main_entered = threading.Event()
    seen = {}

    def fake_main():
        name = threading.current_thread().name
        if name == "safe":
            safe_entered.set()
            release_safe.wait(timeout=5.0)
        else:
            main_entered.set()
        seen[name] = train.read_checkpoint("checkpoint")["marker"]
        return 0

    monkeypatch.setattr(train, "main", fake_main)
    safe_thread = threading.Thread(target=training_cli.safe_main, name="safe")
    main_thread = threading.Thread(target=training_cli.main, name="main")
    try:
        safe_thread.start()
        assert safe_entered.wait(timeout=5.0)
        main_thread.start()
        entered_while_safe_ran = main_entered.wait(timeout=0.3)
    finally:
        release_safe.set()
        safe_thread.join(timeout=5.0)
        main_thread.join(timeout=5.0)

    assert not safe_thread.is_alive() and not main_thread.is_alive()
    assert not entered_while_safe_ran
    assert seen == {"safe": "safe", "main": "trusted"}
    assert train.read_checkpoint("checkpoint")["marker"] == "trusted"


def test_checkpoint_kv_heads_treats_null_as_query_heads():
    import training_cli

    state = {"metadata": {"model_config": {"num_heads": 4, "num_kv_heads": None}}}
    assert training_cli._checkpoint_kv_heads(state) == 4


# ---------------------------------------------------------------------------
# Final focused repair regressions


def _terminal_export(array):
    while isinstance(array, np.ndarray):
        array = array.base
    return array


def test_view_export_interface_cannot_be_edited_into_a_writable_alias():
    cache = KVCacheBuffer(2)
    view = cache.append(_chunk(value=1.0), _chunk(value=2.0))
    export = _terminal_export(view["k"])

    interface = export.__array_interface__
    interface["data"] = (interface["data"][0], False)
    alias = np.asarray(export)
    assert not alias.flags.writeable
    with pytest.raises(ValueError):
        alias.flags.writeable = True

    with pytest.raises((AttributeError, TypeError)):
        export.__array_interface__ = dict(interface)
    with pytest.raises((AttributeError, TypeError)):
        export._owner = np.zeros(1)

    np.testing.assert_array_equal(cache.snapshot()["k"], _chunk(value=1.0))


def test_checkpoint_conversion_detaches_sets_inside_object_arrays():
    checkpoint, blob = _checkpoint_with_object_metadata()
    tags = {"alpha", "beta"}
    frozen = frozenset({1, 2})
    blob[2] = tags
    checkpoint["metadata"]["frozen"] = frozen
    checkpoint["metadata"]["raw"] = bytearray(b"ab")

    converted = convert_gpt_checkpoint_kv_heads(checkpoint, 4)
    copied = converted["metadata"]["blob"][2]
    assert copied == {"alpha", "beta"} and copied is not tags
    tags.add("late")
    assert copied == {"alpha", "beta"}
    assert converted["metadata"]["frozen"] == frozen
    raw = converted["metadata"]["raw"]
    checkpoint["metadata"]["raw"][0] = ord("z")
    assert raw == bytearray(b"ab")


def test_persistent_fork_shares_read_only_keep_mask_without_copying():
    from nn import PersistentGPTKVCache, infer_gpt_with_persistent_kv_cache

    model = _gpt()
    cache = PersistentGPTKVCache(model)
    infer_gpt_with_persistent_kv_cache(model, _tokens(1, 2, 3), cache)
    child = cache.fork()
    assert child._key_keep is cache._key_keep
    assert not cache._key_keep.flags.writeable
    # The child still enforces the inherited visibility after the O(1) fork.
    with pytest.raises(ValueError, match="cached"):
        infer_gpt_with_persistent_kv_cache(
            model, _tokens(4), child,
            attention_mask=np.array([[False, True, True, True]]),
        )
    infer_gpt_with_persistent_kv_cache(model, _tokens(4), child)
    assert cache.length == 3 and child.length == 4
    assert cache._key_keep.shape == (1, 3)
