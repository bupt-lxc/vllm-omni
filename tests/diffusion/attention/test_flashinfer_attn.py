# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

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


@pytest.mark.cpu
def test_validated_mask_view_and_bit_packing(monkeypatch):
    batch_mask = torch.tensor(
        [[True, True, False, True, False], [False, True, True, False, True]],
        dtype=torch.bool,
    )
    view = FlashInferAttentionImpl._validated_mask_view(batch_mask, 2, 3, 5)
    assert torch.equal(view, batch_mask[:, None, :].expand(2, 3, 5))

    equal_shape_view = FlashInferAttentionImpl._validated_mask_view(batch_mask, 2, 2, 5)
    assert torch.equal(equal_shape_view, batch_mask[:, None, :].expand(2, 2, 5))

    single_view = FlashInferAttentionImpl._validated_mask_view(batch_mask[:1], 1, 3, 5)
    assert torch.equal(single_view, batch_mask[:1].expand(3, 5))

    shared = torch.arange(15).reshape(3, 5) % 2 == 0
    shared_view = FlashInferAttentionImpl._validated_mask_view(shared, 2, 3, 5)
    assert torch.equal(shared_view, shared)

    four_d = batch_mask[:, None, None, :].expand(2, 1, 3, 5)
    four_d_view = FlashInferAttentionImpl._validated_mask_view(four_d, 2, 3, 5)
    assert torch.equal(four_d_view, batch_mask[:, None, :].expand(2, 3, 5))

    with pytest.raises(ValueError, match="cannot broadcast"):
        FlashInferAttentionImpl._validated_mask_view(torch.ones(4, 5, dtype=torch.bool), 2, 3, 5)

    impl = _impl()
    impl.device = torch.device("cpu")
    shared_bits = torch.tensor(
        [[True, False, True, False, True], [False, True, False, True, False]],
        dtype=torch.bool,
    )
    expected_shared = torch.tensor([85, 1, 85, 1], dtype=torch.uint8)
    assert torch.equal(impl._pack_bool_mask_bits(shared_bits, 2), expected_shared)

    per_sample_bits = torch.stack(
        [shared_bits, torch.tensor([[False] * 5, [True, True, True, False, False]], dtype=torch.bool)]
    )
    expected_per_sample = torch.tensor([85, 1, 224, 0], dtype=torch.uint8)
    assert torch.equal(impl._pack_bool_mask_bits(per_sample_bits, 2), expected_per_sample)

    impl.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError, match="cannot move custom_mask"):
        impl._pack_bool_mask_bits(torch.ones(2, 5, dtype=torch.bool), 2)


@pytest.mark.cpu
def test_pack_mask_skips_all_sync_when_capturing_or_sync_debug(monkeypatch):
    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)

    class _MaskView:
        dtype = torch.bool
        shape = torch.Size((2, 3))
        is_cuda = True

        def all(self):
            raise AssertionError("mask.all() must not run")

        def contiguous(self):
            return torch.ones(2, 3, dtype=torch.bool)

    mask_view = _MaskView()
    monkeypatch.setattr(
        FlashInferAttentionImpl,
        "_validated_mask_view",
        staticmethod(lambda *args: mask_view),
    )

    for capturing, sync_debug in ((True, 0), (False, 1)):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: sync_debug)
        packed = FlashInferAttentionImpl._pack_mask_for_flashinfer(torch.ones(2, 3, dtype=torch.bool), 4, 2, 3)
        assert packed is not None

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_sync_debug_mode", lambda: 0)
    packed = FlashInferAttentionImpl._pack_mask_for_flashinfer(
        torch.ones(2, 3, dtype=torch.bool), 1, 2, 3, allow_elide=False
    )
    assert packed is not None

    impl = _impl()
    seen_masks = []

    def run_batch_prefill(query, key, value, custom_mask):
        assert custom_mask is not None
        seen_masks.append(custom_mask)
        return query.clone()

    impl._run_batch_prefill = run_batch_prefill
    query = torch.randn(1, 2, 1, 4)
    key = torch.randn(1, 3, 1, 4)
    impl.forward_cuda(query, key, key, AttentionMetadata(attn_mask=torch.ones(2, 3, dtype=torch.bool)))
    assert seen_masks and seen_masks[-1] is not None


@pytest.mark.cpu
def test_per_tensor_quantize_fp8_returns_tensor_scale_and_scales_output():
    tensor = torch.tensor([[1.0, -2.0], [3.0, -4.0]])
    quantized, scale = FlashInferAttentionImpl._per_tensor_quantize(tensor, torch.float8_e4m3fn)
    assert quantized.dtype is torch.float8_e4m3fn
    assert isinstance(scale, torch.Tensor)
    assert scale.shape == ()
    assert scale.dtype is torch.float32
    torch.testing.assert_close(quantized.float() * scale, tensor, atol=0.3, rtol=0.1)

    class _Wrapper:
        def __init__(self, fallback):
            self.fallback = fallback
            self.calls = []

        def run(self, query, key, value, **kwargs):
            self.calls.append(kwargs)
            if self.fallback and len(self.calls) == 1:
                raise NotImplementedError
            return torch.ones_like(query)

    query = torch.ones(2, 1)
    scale = torch.tensor(3.0)

    impl = _impl()
    impl._wrapper = _Wrapper(False)
    output = impl._run_wrapper(query, query, query, 1.0, 1.0, scale)
    torch.testing.assert_close(output, torch.full_like(query, 3.0))
    assert impl._wrapper.calls[0]["v_scale"] == 1.0

    impl._wrapper = _Wrapper(True)
    output = impl._run_wrapper(query, query, query, 1.0, 1.0, scale)
    torch.testing.assert_close(output, torch.full_like(query, 3.0))
    assert len(impl._wrapper.calls) == 2

    impl._wrapper = _Wrapper(True)
    with pytest.raises(NotImplementedError, match="quantizing QK"):
        impl._run_wrapper(query, query, query, torch.tensor(1.0), 1.0, scale)


@pytest.mark.cpu
def test_ensure_plan_flashinfer_mask_updates_and_captured_wrapper_lifecycle(monkeypatch):
    class _FakeFlashInferWrapper:
        def __init__(self, *args, **kwargs):
            self._custom_mask_buf = None
            self._mask_indptr_buf = None
            self.plan_calls = 0

        def plan(self, *args, **kwargs):
            self.plan_calls += 1
            packed_mask = kwargs.get("packed_custom_mask")
            self._custom_mask_buf = None if packed_mask is None else packed_mask.clone()

    monkeypatch.setattr(flashinfer_attn, "HAS_FLASHINFER", True)
    monkeypatch.setattr(flashinfer_attn, "BatchPrefillWithRaggedKVCacheWrapper", _FakeFlashInferWrapper, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def make_key(qo_len, kv_len, has_custom_mask):
        return FlashInferAttentionImpl._WrapperPlanKey(
            2,
            qo_len,
            kv_len,
            1,
            1,
            4,
            4,
            4,
            torch.float16,
            torch.float16,
            torch.float16,
            torch.float16,
            False,
            0.5,
            has_custom_mask,
        )

    impl = _impl()
    impl.device = torch.device("cpu")
    impl._workspace = torch.empty(0)
    impl._qo_indptr = None
    impl._kv_indptr = None
    impl._mask_indptr = None
    impl._plan_key = None
    impl._captured_wrappers = {}
    impl._wrapper = _FakeFlashInferWrapper()
    key_a = make_key(3, 5, True)
    mask_a = torch.ones(2, 3, 5, dtype=torch.bool)
    impl._ensure_plan(key_a, mask_a)
    assert impl._wrapper.plan_calls == 1
    assert torch.equal(impl._mask_indptr, torch.tensor([0, 2, 4], dtype=torch.int32))
    assert impl._wrapper._custom_mask_buf is not None
    packed_a = impl._wrapper._custom_mask_buf.clone()
    mask_b = mask_a.clone()
    mask_b[0, 0, 0] = False
    impl._ensure_plan(key_a, mask_b)
    assert impl._wrapper.plan_calls == 1
    assert not torch.equal(impl._wrapper._custom_mask_buf, packed_a)
    key_b = make_key(2, 7, True)
    impl._ensure_plan(key_b, torch.ones(2, 2, 7, dtype=torch.bool))
    assert impl._wrapper.plan_calls == 2
    impl._ensure_plan(make_key(2, 7, False), None)
    assert impl._wrapper._custom_mask_buf is None
    assert impl._wrapper._mask_indptr_buf is None

    impl.device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    key_c = make_key(3, 5, False)
    impl._ensure_plan(key_c, None)
    wrapper_a = impl._wrapper
    wrapper_a_plan_calls = wrapper_a.plan_calls
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    impl._ensure_plan(key_c, None)
    key_d = make_key(2, 5, False)
    with pytest.raises(RuntimeError, match="cannot plan a new attention shape"):
        impl._ensure_plan(key_d, None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    impl._ensure_plan(key_d, None)
    wrapper_b = impl._wrapper
    assert wrapper_b is not wrapper_a
    assert wrapper_a.plan_calls == wrapper_a_plan_calls
    impl._ensure_plan(key_c, None)
    assert impl._wrapper is wrapper_a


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


def _sdpa_reference(query, key, value, mask, scale):
    return F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=mask,
        scale=scale,
    ).transpose(1, 2)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize(
    "mask_layout",
    ["batch_key", "shared_qk"],
)
def test_flashinfer_fa2_2d_batch_key_mask_matches_sdpa(mask_layout):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for real FlashInfer execution")
    if not flashinfer_attn.HAS_FLASHINFER:
        pytest.skip("FlashInfer is not installed")

    torch.manual_seed(0)
    head_dim = 64
    impl = FlashInferAttentionImpl(
        num_heads=2,
        head_size=head_dim,
        softmax_scale=head_dim**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "fa2"}},
    )
    shapes = [(2, 3, 5), (2, 2, 5)] if mask_layout == "batch_key" else [(2, 3, 5)]
    for batch_size, qo_len, kv_len in shapes:
        query = torch.randn(batch_size, qo_len, 2, head_dim, device=impl.device, dtype=torch.bfloat16)
        key = torch.randn(batch_size, kv_len, 2, head_dim, device=impl.device, dtype=torch.bfloat16)
        value = torch.randn(batch_size, kv_len, 2, head_dim, device=impl.device, dtype=torch.bfloat16)
        if mask_layout == "batch_key":
            mask = torch.ones(batch_size, kv_len, device=impl.device, dtype=torch.bool)
            mask[0, -1] = False
            mask[1, 0] = False
            sdpa_mask = mask[:, None, None, :]
        else:
            mask = torch.ones(qo_len, kv_len, device=impl.device, dtype=torch.bool)
            mask[0, -1] = False
            mask[1, 0] = False
            sdpa_mask = mask[None, None, :, :]
        actual = impl.forward_cuda(query, key, value, AttentionMetadata(attn_mask=mask))
        expected = _sdpa_reference(query, key, value, sdpa_mask, head_dim**-0.5)
        torch.testing.assert_close(actual.float(), expected.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_flashinfer_fa2_cuda_graph_capture_and_replay_with_dynamic_mask():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for real FlashInfer execution")
    if not flashinfer_attn.HAS_FLASHINFER:
        pytest.skip("FlashInfer is not installed")

    torch.manual_seed(1)
    head_dim = 64
    batch_size, qo_len, kv_len = 2, 3, 5
    graph_impl = FlashInferAttentionImpl(
        num_heads=2,
        head_size=head_dim,
        softmax_scale=head_dim**-0.5,
        backend_kwargs={"quant": {"flashinfer_backend": "fa2"}},
    )

    def attention_forward(*, query, key, value, mask):
        return graph_impl.forward_cuda(query, key, value, AttentionMetadata(attn_mask=mask))

    graphed = GraphedForward(attention_forward, device=graph_impl.device, warmup_iters=1, name="flashinfer")

    all_true_mask = torch.ones(batch_size, kv_len, device=graph_impl.device, dtype=torch.bool)
    dynamic_mask = all_true_mask.clone()
    dynamic_mask[0, 0] = False
    dynamic_mask[1, -1] = False
    for mask in (all_true_mask, None, dynamic_mask, None):
        query = torch.randn(batch_size, qo_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
        key = torch.randn(batch_size, kv_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
        value = torch.randn(batch_size, kv_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
        output = graphed(query=query, key=key, value=value, mask=mask)
        torch.accelerator.synchronize()
        reference_mask = None if mask is None else mask[:, None, None, :]
        expected = _sdpa_reference(query, key, value, reference_mask, head_dim**-0.5)
        torch.testing.assert_close(output.float(), expected.float(), atol=2e-2, rtol=2e-2)

    eager_query = torch.randn(batch_size, qo_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
    eager_key = torch.randn(batch_size, kv_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
    eager_value = torch.randn(batch_size, kv_len, 2, head_dim, device=graph_impl.device, dtype=torch.bfloat16)
    eager_output = graph_impl.forward_cuda(
        eager_query,
        eager_key,
        eager_value,
        AttentionMetadata(attn_mask=dynamic_mask),
    )
    torch.accelerator.synchronize()
    expected = _sdpa_reference(eager_query, eager_key, eager_value, dynamic_mask[:, None, None, :], head_dim**-0.5)
    torch.testing.assert_close(eager_output.float(), expected.float(), atol=2e-2, rtol=2e-2)
    assert graphed.stats()["eager_calls"] == 0
    assert graphed.stats()["captures"] == 2

    v_static = torch.ones(32, device=graph_impl.device, dtype=torch.bfloat16)
    fp8_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fp8_graph):
        quantized, scale = FlashInferAttentionImpl._per_tensor_quantize(v_static, torch.float8_e4m3fn)
    v_static.fill_(4)
    fp8_graph.replay()
    torch.accelerator.synchronize()
    expected_quantized, expected_scale = FlashInferAttentionImpl._per_tensor_quantize(v_static, torch.float8_e4m3fn)
    torch.testing.assert_close(scale, expected_scale, atol=0, rtol=0)
    torch.testing.assert_close(quantized.float(), expected_quantized.float(), atol=0, rtol=0)
