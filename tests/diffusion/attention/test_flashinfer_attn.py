# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import flashinfer_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.flashinfer_attn import (
    FlashInferAttentionBackend,
    FlashInferAttentionImpl,
)
from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.data import AttentionSpec, AttnQuantSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _impl(*, causal: bool = False, backend_explicit: bool = False):
    # Avoid CUDA/wrapper init with an initialized-state double.
    obj = FlashInferAttentionImpl.__new__(FlashInferAttentionImpl)
    obj.causal = causal
    obj.softmax_scale = 0.5
    obj.flashinfer_backend = "fa2"
    obj.dtype_qk = None
    obj.dtype_vo = None
    obj.backend_explicit = backend_explicit
    obj._sdpa_fallback = None
    # __new__ bypasses __init__; the mask reject/fallback decisions run inside
    # the boundary op now, so those paths need the op token __init__ would
    # have built.
    obj._op_handle = flashinfer_attn._register_impl_for_boundary_op(obj)
    obj._op_token = torch.tensor(obj._op_handle, dtype=torch.int64)
    return obj


def _shared_impl(*, device: torch.device | None = None, backend: str = "fa2"):
    obj = FlashInferAttentionImpl.__new__(FlashInferAttentionImpl)
    obj.causal = False
    obj.softmax_scale = 0.5
    obj.device = device or torch.device("cpu")
    obj.flashinfer_backend = backend
    obj.dtype_qk = None
    obj.dtype_vo = None
    obj.backend_explicit = True
    obj._sdpa_fallback = None
    obj._wrapper = None
    obj._active_wrapper = None
    obj._qo_indptr = None
    obj._kv_indptr = None
    obj._plan_key = None
    return obj


class _TestWrapper:
    def __init__(self, workspace, **kwargs):
        self.workspace = workspace
        self.plan_calls = 0
        self.run_calls = 0
        self.fail_plan = False

    def plan(self, *args, **kwargs):
        self.plan_calls += 1
        if self.fail_plan:
            raise RuntimeError("plan failure")

    def run(self, query, key, value, **kwargs):
        self.run_calls += 1
        return query


def _install_test_wrapper(monkeypatch):
    wrappers = []

    class Wrapper(_TestWrapper):
        def __init__(self, workspace, **kwargs):
            super().__init__(workspace, **kwargs)
            wrappers.append(self)

    monkeypatch.setattr(flashinfer_attn, "BatchPrefillWithRaggedKVCacheWrapper", Wrapper)
    return wrappers


def _run_shared(impl, *, kv_len: int = 2, custom_mask: torch.Tensor | None = None):
    query = torch.randn(1, 2, 1, 4)
    key = torch.randn(1, kv_len, 1, 4)
    value = torch.randn(1, kv_len, 1, 4)
    return impl._run_batch_prefill(query, key, value, custom_mask)


def _plan_key(*, qo_len: int = 2, kv_len: int = 2, has_custom_mask: bool = False):
    return FlashInferAttentionImpl._WrapperPlanKey(
        batch_size=1,
        qo_len=qo_len,
        kv_len=kv_len,
        num_q_heads=1,
        num_kv_heads=1,
        head_dim_qk=4,
        head_dim_k=4,
        head_dim_vo=4,
        q_dtype=torch.float32,
        k_dtype=torch.float32,
        v_dtype=torch.float32,
        o_dtype=torch.float32,
        causal=False,
        softmax_scale=0.5,
        has_custom_mask=has_custom_mask,
    )


def _shared_entry(wrapper, key, *, captured: bool = False):
    return flashinfer_attn._SharedWrapperEntry(
        wrapper=wrapper,
        qo_indptr=torch.tensor([0, key.qo_len], dtype=torch.int32),
        kv_indptr=torch.tensor([0, key.kv_len], dtype=torch.int32),
        captured=captured,
    )


@pytest.fixture(autouse=True)
def _clear_shared_flashinfer_state():
    flashinfer_attn.clear_flashinfer_workspaces()
    yield
    flashinfer_attn.clear_flashinfer_workspaces()


@pytest.mark.cpu
def test_flashinfer_lazy_init_and_shared_workspace_reuse(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    monkeypatch.setattr(flashinfer_attn, "flashinfer", SimpleNamespace(__version__="0.6.16"), raising=False)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(
        FlashInferAttentionImpl,
        "_select_backend",
        staticmethod(lambda requested_backend, device=None: requested_backend),
    )

    def fail_wrapper(*args, **kwargs):
        raise AssertionError("wrapper was created during initialization")

    monkeypatch.setattr(flashinfer_attn, "BatchPrefillWithRaggedKVCacheWrapper", fail_wrapper)
    impl = FlashInferAttentionImpl(
        num_heads=1,
        head_size=4,
        softmax_scale=0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "fa2"}},
    )

    assert impl._wrapper is None
    assert impl._active_wrapper is None
    assert not flashinfer_attn._SHARED_FLOAT_WORKSPACES
    assert not flashinfer_attn._SHARED_WRAPPERS

    monkeypatch.setattr(flashinfer_attn, "_FLOAT_WORKSPACE_BYTES", 64)
    wrappers = _install_test_wrapper(monkeypatch)
    first = _shared_impl()
    second = _shared_impl()
    _run_shared(first)
    _run_shared(second)

    assert len(wrappers) == 1
    assert wrappers[0].plan_calls == 1
    assert wrappers[0].run_calls == 2
    assert len(flashinfer_attn._SHARED_FLOAT_WORKSPACES) == 1
    assert len(flashinfer_attn._SHARED_WRAPPERS) == 1

    _run_shared(second, kv_len=3)
    assert len(wrappers) == 2
    assert wrappers[0].workspace is wrappers[1].workspace
    assert len(flashinfer_attn._SHARED_FLOAT_WORKSPACES) == 1

    cute = _shared_impl(backend="cute-dsl")
    _run_shared(cute)
    assert (torch.device("cpu"), 0) in flashinfer_attn._SHARED_FLOAT_WORKSPACES
    assert flashinfer_attn._SHARED_FLOAT_WORKSPACES[(torch.device("cpu"), 0)].numel() == 0
    assert len(flashinfer_attn._SHARED_FLOAT_WORKSPACES) == 2


@pytest.mark.cpu
def test_flashinfer_lru_eviction_and_capture_pinning(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "_MAX_SHARED_WRAPPERS_PER_BACKEND", 2)
    monkeypatch.setattr(flashinfer_attn, "_FLOAT_WORKSPACE_BYTES", 64)
    wrappers = _install_test_wrapper(monkeypatch)
    impl = _shared_impl()

    _run_shared(impl, kv_len=2)
    _run_shared(impl, kv_len=3)
    _run_shared(impl, kv_len=2)
    pool = flashinfer_attn._SHARED_WRAPPERS[(torch.device("cpu"), "fa2")]
    assert [key.kv_len for key in pool] == [3, 2]
    wrapper_for_three = pool[_plan_key(kv_len=3)].wrapper

    _run_shared(impl, kv_len=4)
    assert len(wrappers) == 2
    assert [key.kv_len for key in pool] == [2, 4]
    assert pool[_plan_key(kv_len=4)].wrapper is wrapper_for_three

    pool[_plan_key(kv_len=2)].captured = True
    wrapper_for_four = pool[_plan_key(kv_len=4)].wrapper
    _run_shared(impl, kv_len=5)
    assert len(wrappers) == 2
    assert [key.kv_len for key in pool] == [2, 5]
    assert pool[_plan_key(kv_len=5)].wrapper is wrapper_for_four

    pool[_plan_key(kv_len=5)].captured = True
    _run_shared(impl, kv_len=6)
    assert len(wrappers) == 3
    assert [key.kv_len for key in pool] == [2, 5, 6]


@pytest.mark.cpu
def test_flashinfer_custom_mask_replan_and_capture_guards(monkeypatch):
    wrappers = _install_test_wrapper(monkeypatch)
    impl = _shared_impl()
    mask = torch.tensor([[True, False], [True, True]])
    _run_shared(impl, custom_mask=mask)
    _run_shared(impl, custom_mask=mask)
    assert len(wrappers) == 1
    assert wrappers[0].plan_calls == 2
    wrappers[0].fail_plan = True
    with pytest.raises(RuntimeError, match="plan failure"):
        _run_shared(impl, custom_mask=mask)
    assert not flashinfer_attn._SHARED_WRAPPERS

    monkeypatch.setattr(flashinfer_attn, "_MAX_SHARED_WRAPPERS_PER_BACKEND", 1)
    _run_shared(impl, kv_len=2)
    wrappers[-1].fail_plan = True
    with pytest.raises(RuntimeError, match="plan failure"):
        _run_shared(impl, kv_len=3)
    assert not flashinfer_attn._SHARED_WRAPPERS

    key = _plan_key(kv_len=4)

    def fail_wrapper(*args, **kwargs):
        raise RuntimeError("wrapper construction failure")

    monkeypatch.setattr(flashinfer_attn, "BatchPrefillWithRaggedKVCacheWrapper", fail_wrapper)
    with pytest.raises(RuntimeError, match="wrapper construction failure"):
        impl._acquire_shared_wrapper(key, None)
    assert not flashinfer_attn._SHARED_WRAPPERS

    flashinfer_attn._SHARED_FLOAT_WORKSPACES.clear()
    cuda_impl = _shared_impl(device=torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    try:
        with pytest.raises(RuntimeError, match="warmed up eagerly"):
            cuda_impl._acquire_shared_wrapper(_plan_key(), None)
        assert not flashinfer_attn._SHARED_FLOAT_WORKSPACES
        assert not flashinfer_attn._SHARED_WRAPPERS

        plain_key = _plan_key()
        plain_wrapper = _TestWrapper(torch.empty(0))
        plain_entry = _shared_entry(plain_wrapper, plain_key)
        pool_key = (cuda_impl.device, cuda_impl.flashinfer_backend)
        flashinfer_attn._SHARED_WRAPPERS[pool_key] = OrderedDict({plain_key: plain_entry})
        assert cuda_impl._acquire_shared_wrapper(plain_key, None) is plain_wrapper
        assert plain_wrapper.plan_calls == 0
        assert plain_entry.captured is True

        custom_key = _plan_key(has_custom_mask=True)
        custom_wrapper = _TestWrapper(torch.empty(0))
        custom_entry = _shared_entry(custom_wrapper, custom_key)
        flashinfer_attn._SHARED_WRAPPERS[pool_key][custom_key] = custom_entry
        with pytest.raises(RuntimeError, match="custom-mask planning"):
            cuda_impl._acquire_shared_wrapper(custom_key, torch.ones(4, dtype=torch.bool))
        assert custom_wrapper.plan_calls == 0
        assert custom_key in flashinfer_attn._SHARED_WRAPPERS[pool_key]
    finally:
        flashinfer_attn._SHARED_WRAPPERS.clear()
        flashinfer_attn._SHARED_FLOAT_WORKSPACES.clear()


@pytest.mark.cpu
def test_flashinfer_clear_workspaces_scoping_and_guards(monkeypatch, mocker):
    device_a = torch.device("cuda", 0)
    device_b = torch.device("cuda", 1)
    key_a = _plan_key(kv_len=2)
    key_b = _plan_key(kv_len=3)
    graph_invalidations: list[str] = []
    graph_mod = SimpleNamespace(invalidate_denoise_graphs=graph_invalidations.append)
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", graph_mod)
    flashinfer_attn._SHARED_WRAPPERS[(device_a, "fa2")] = OrderedDict(
        {key_a: _shared_entry(_TestWrapper(torch.empty(0)), key_a)}
    )
    flashinfer_attn._SHARED_WRAPPERS[(device_b, "fa2")] = OrderedDict(
        {key_b: _shared_entry(_TestWrapper(torch.empty(0)), key_b)}
    )
    flashinfer_attn._SHARED_FLOAT_WORKSPACES[(device_a, 0)] = torch.empty(0)
    flashinfer_attn._SHARED_FLOAT_WORKSPACES[(device_b, 0)] = torch.empty(0)

    try:
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
        with pytest.raises(RuntimeError, match="Cannot clear FLASHINFER_ATTN workspaces"):
            flashinfer_attn.clear_flashinfer_workspaces()
        assert (device_a, "fa2") in flashinfer_attn._SHARED_WRAPPERS
        assert (device_b, "fa2") in flashinfer_attn._SHARED_WRAPPERS

        events: list[object] = []
        monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
        stream = SimpleNamespace(is_capturing=lambda: False)
        current_stream = mocker.patch.object(torch.cuda, "current_stream", return_value=stream)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        synchronize = mocker.patch.object(
            torch.accelerator,
            "synchronize",
            side_effect=lambda device: events.append(("synchronize", device)),
        )
        graph_mod.invalidate_denoise_graphs = lambda reason: events.append(("invalidate", reason))
        flashinfer_attn.clear_flashinfer_workspaces(device_b)
        assert current_stream.call_args_list == [mocker.call(device_b)]
        assert (device_a, "fa2") in flashinfer_attn._SHARED_WRAPPERS
        assert (device_b, "fa2") not in flashinfer_attn._SHARED_WRAPPERS
        assert (device_a, 0) in flashinfer_attn._SHARED_FLOAT_WORKSPACES
        assert (device_b, 0) not in flashinfer_attn._SHARED_FLOAT_WORKSPACES
        assert events == [("invalidate", "FLASHINFER_ATTN workspaces cleared"), ("synchronize", device_b)]
        synchronize.assert_called_once_with(device_b)

        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        flashinfer_attn.clear_flashinfer_workspaces()
        assert not flashinfer_attn._SHARED_WRAPPERS
        assert not flashinfer_attn._SHARED_FLOAT_WORKSPACES
        assert synchronize.call_args_list == [mocker.call(device_b), mocker.call(device_a)]
    finally:
        flashinfer_attn._SHARED_WRAPPERS.clear()
        flashinfer_attn._SHARED_FLOAT_WORKSPACES.clear()


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_flashinfer_real_shared_workspace_and_graph_replay():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for real FlashInfer execution")
    if not flashinfer_attn.HAS_FLASHINFER:
        pytest.skip("FlashInfer is not installed")

    device = torch.device("cuda", torch.accelerator.current_device_index())
    allocated_before_init = torch.accelerator.memory_allocated(device)
    self_impl = FlashInferAttentionImpl(
        num_heads=2,
        head_size=64,
        softmax_scale=64**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "fa2"}},
    )
    cross_impl = FlashInferAttentionImpl(
        num_heads=2,
        head_size=64,
        softmax_scale=64**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "fa2"}},
    )

    assert torch.accelerator.memory_allocated(device) - allocated_before_init == 0
    assert self_impl.device == device
    assert not flashinfer_attn._SHARED_FLOAT_WORKSPACES
    assert not flashinfer_attn._SHARED_WRAPPERS

    self_q = torch.randn(1, 4, 2, 64, device=device, dtype=torch.bfloat16)
    self_k = torch.randn(1, 4, 2, 64, device=device, dtype=torch.bfloat16)
    self_v = torch.randn(1, 4, 2, 64, device=device, dtype=torch.bfloat16)
    cross_q = torch.randn(1, 3, 2, 64, device=device, dtype=torch.bfloat16)
    cross_k = torch.randn(1, 5, 2, 64, device=device, dtype=torch.bfloat16)
    cross_v = torch.randn(1, 5, 2, 64, device=device, dtype=torch.bfloat16)

    allocated_before_forwards = torch.accelerator.memory_allocated(device)
    self_out = self_impl.forward_cuda(self_q, self_k, self_v)
    cross_out = cross_impl.forward_cuda(cross_q, cross_k, cross_v)
    allocated_after_forwards = torch.accelerator.memory_allocated(device)
    assert (
        allocated_after_forwards - allocated_before_forwards
        <= flashinfer_attn._FLOAT_WORKSPACE_BYTES + 2 * 8 * 1024 * 1024 + 4 * 1024 * 1024
    )
    self_expected = torch.nn.functional.scaled_dot_product_attention(
        self_q.transpose(1, 2),
        self_k.transpose(1, 2),
        self_v.transpose(1, 2),
        scale=64**-0.5,
    ).transpose(1, 2)
    cross_expected = torch.nn.functional.scaled_dot_product_attention(
        cross_q.transpose(1, 2),
        cross_k.transpose(1, 2),
        cross_v.transpose(1, 2),
        scale=64**-0.5,
    ).transpose(1, 2)
    torch.testing.assert_close(self_out.float(), self_expected.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(cross_out.float(), cross_expected.float(), atol=2e-2, rtol=2e-2)

    assert len(flashinfer_attn._SHARED_FLOAT_WORKSPACES) == 1
    workspace = next(iter(flashinfer_attn._SHARED_FLOAT_WORKSPACES.values()))
    assert workspace.numel() == flashinfer_attn._FLOAT_WORKSPACE_BYTES
    assert len(flashinfer_attn._SHARED_WRAPPERS[(device, "fa2")]) == 2

    class _TwoShape(nn.Module):
        def forward(self, query, key, value):
            if query.shape[1] == self_q.shape[1]:
                return self_impl.forward_cuda(query, key, value)
            return cross_impl.forward_cuda(query, key, value)

    graph = GraphedForward(_TwoShape(), device=device, warmup_iters=1, name="flashinfer")
    try:
        replay_self = graph(query=self_q, key=self_k, value=self_v)
        replay_cross = graph(query=cross_q, key=cross_k, value=cross_v)
        replay_self_again = graph(query=self_q, key=self_k, value=self_v)
        replay_cross_again = graph(query=cross_q, key=cross_k, value=cross_v)

        torch.testing.assert_close(replay_self, self_out, atol=0, rtol=0)
        torch.testing.assert_close(replay_cross, cross_out, atol=0, rtol=0)
        torch.testing.assert_close(replay_self_again, self_out, atol=0, rtol=0)
        torch.testing.assert_close(replay_cross_again, cross_out, atol=0, rtol=0)
        assert graph.enabled is True
        assert graph.captures == 2
        assert graph.replays == 4
        assert graph.eager_calls == 0
        assert all(entry.captured for entry in flashinfer_attn._SHARED_WRAPPERS[(device, "fa2")].values())
    finally:
        graph.release_captured_graphs()
        flashinfer_attn.clear_flashinfer_workspaces()

    assert not flashinfer_attn._SHARED_FLOAT_WORKSPACES
    assert not flashinfer_attn._SHARED_WRAPPERS


@pytest.mark.cpu
def test_flashinfer_rejects_float_mask_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    query = torch.randn(1, 2, 2, 8)
    metadata = AttentionMetadata(attn_mask=torch.zeros(2, 2))

    with pytest.raises(ValueError, match="boolean-only"):
        _impl(backend_explicit=True).forward_cuda(query, query, query, metadata)


@pytest.mark.cpu
def test_flashinfer_rejects_causal_custom_mask_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    query = torch.randn(1, 2, 2, 8)
    metadata = AttentionMetadata(attn_mask=torch.tensor([[True, False], [True, True]]))

    with pytest.raises(ValueError, match="causal=True"):
        _impl(causal=True, backend_explicit=True).forward_cuda(query, query, query, metadata)


@pytest.mark.cpu
def test_explicit_cute_dsl_rejects_custom_mask_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    impl = _impl(backend_explicit=True)
    impl.flashinfer_backend = "cute-dsl"
    query = torch.randn(1, 2, 2, 8)
    metadata = AttentionMetadata(attn_mask=torch.tensor([[True, False], [True, True]]))

    with pytest.raises(ValueError, match="cute-dsl"):
        impl.forward_cuda(query, query, query, metadata)


@pytest.mark.cpu
def test_auto_cute_dsl_falls_back_to_sdpa_for_custom_mask(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    impl = _impl(backend_explicit=False)
    impl.flashinfer_backend = "cute-dsl"
    impl._run_batch_prefill = lambda *args, **kwargs: pytest.fail("unexpected cute-dsl prefill")
    query = torch.randn(1, 2, 2, 8)
    metadata = AttentionMetadata(attn_mask=torch.tensor([[True, False], [True, True]]))

    output = impl.forward_cuda(query, query, query, metadata)

    assert output.shape == query.shape


@pytest.mark.cpu
def test_explicit_cute_dsl_is_not_mask_capable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 0))
    spec = AttentionSpec(backend="FLASHINFER_ATTN")

    assert FlashInferAttentionBackend.supports_attention_mask() is True
    assert FlashInferAttentionBackend.supports_attention_mask(spec) is False


@pytest.mark.cpu
def test_explicit_fa2_flashinfer_is_mask_capable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 0))
    spec = AttentionSpec(backend="FLASHINFER_ATTN", quant=AttnQuantSpec(flashinfer_backend="fa2"))

    assert FlashInferAttentionBackend.supports_attention_mask(spec) is True


@pytest.mark.cpu
def test_explicit_fa2_backend_kwargs_select_fa2_on_blackwell(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 0))
    spec = AttentionSpec(backend="FLASHINFER_ATTN", quant=AttnQuantSpec(flashinfer_backend="fa2"))
    kwargs = spec.backend_kwargs() or {}
    requested = (kwargs.get("quant") or {}).get("flashinfer_backend", "auto")

    assert kwargs == {"quant": {"flashinfer_backend": "fa2"}}
    assert FlashInferAttentionImpl._select_backend(requested) == "fa2"
    assert FlashInferAttentionBackend.supports_attention_mask(spec) is True


@pytest.mark.cpu
def test_auto_flashinfer_backend_kwargs_select_cute_dsl_on_blackwell(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (10, 0))
    spec = AttentionSpec(backend="FLASHINFER_ATTN")
    kwargs = spec.backend_kwargs() or {}
    requested = (kwargs.get("quant") or {}).get("flashinfer_backend", "auto")

    assert "quant" not in kwargs
    assert FlashInferAttentionImpl._select_backend(requested) == "cute-dsl"
    assert FlashInferAttentionBackend.supports_attention_mask(spec) is False


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("capability", "expected"),
    [((8, 0), "fa2"), ((9, 0), "fa3"), ((10, 0), "cute-dsl"), ((12, 0), "fa2"), ((12, 1), "fa2")],
)
def test_auto_flashinfer_backend_by_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: capability)

    assert FlashInferAttentionImpl._select_backend("auto") == expected
    spec = AttentionSpec(backend="FLASHINFER_ATTN")
    assert FlashInferAttentionBackend.supports_attention_mask(spec) is (expected != "cute-dsl")


@pytest.mark.cpu
def test_hopper_explicit_flashinfer_is_mask_capable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: (9, 0))
    spec = AttentionSpec(backend="FLASHINFER_ATTN")

    assert FlashInferAttentionBackend.supports_attention_mask(spec) is True


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_flashinfer_real_init_selects_fa2_on_sm80():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for real FlashInfer initialization")
    if not flashinfer_attn.HAS_FLASHINFER:
        pytest.skip("FlashInfer is not installed")
    if torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("This regression test targets A100/SM80")

    impl = FlashInferAttentionImpl(
        num_heads=2,
        head_size=128,
        softmax_scale=128**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "auto"}},
    )

    assert impl.flashinfer_backend == "fa2"


@pytest.mark.cpu
def test_valid_kv_length_slices_key_value_prefix_instead_of_masking(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    seen: dict[str, object] = {}

    def fake_op(query, key, value, mask, token):
        seen.update(key=key.shape, value=value.shape, mask=mask)
        return torch.empty_like(query)

    monkeypatch.setattr(flashinfer_attn, "_flashinfer_attention_op", fake_op)
    query = torch.randn(1, 8, 2, 16)
    metadata = AttentionMetadata(extra={"valid_kv_length": 5})

    _impl(backend_explicit=True).forward_cuda(query, query, query, metadata)

    assert FlashInferAttentionBackend.supports_prefix_kv_slicing
    assert seen == {"key": (1, 5, 2, 16), "value": (1, 5, 2, 16), "mask": None}


@hardware_test(res={"cuda": "B200"}, num_cards=1)
def test_cute_dsl_matches_sdpa_for_strided_value_and_kv_prefix():
    if not torch.cuda.is_available() or not flashinfer_attn.HAS_FLASHINFER:
        pytest.skip("CUDA and FlashInfer are required")
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("cute-dsl prefill targets SM100")
    torch.manual_seed(0)
    tokens, valid, heads, head_dim = 1031, 1000, 4, 128
    impl = FlashInferAttentionImpl(
        num_heads=heads,
        head_size=head_dim,
        softmax_scale=head_dim**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "cute-dsl"}},
    )
    assert impl.flashinfer_backend == "cute-dsl"
    qkv = torch.randn(1, tokens, 3, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    query, key, value = qkv.unbind(2)
    assert not value.is_contiguous()

    output = impl.forward_cuda(query, key, value, AttentionMetadata(extra={"valid_kv_length": valid}))

    expected = torch.nn.functional.scaled_dot_product_attention(
        *(t.transpose(1, 2).float() for t in (query, key[:, :valid], value[:, :valid])),
        scale=head_dim**-0.5,
    ).transpose(1, 2)
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)


@hardware_test(res={"cuda": ["L4", "B200"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(("tokens", "heads", "head_dim"), [(2, 3, 64), (257, 56, 128), (64, 7, 96)])
def test_dense_tokens_copies_token_strided_view_exactly(tokens, heads, head_dim):
    qkv = torch.randn(tokens, 3, heads * head_dim, device="cuda", dtype=torch.bfloat16)
    value = qkv[:, 2].view(tokens, heads, head_dim)
    assert not value.is_contiguous()

    dense = flashinfer_attn._dense_tokens(value)

    assert dense.is_contiguous()
    assert torch.equal(dense, value)
