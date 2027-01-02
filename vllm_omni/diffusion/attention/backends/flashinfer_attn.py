# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import itertools
import weakref
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import torch
from packaging.version import InvalidVersion, Version
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    BlockSparseAdapter,
)
from vllm_omni.diffusion.attention.block_selection.abstract import BlockSelection
from vllm_omni.diffusion.attention.capabilities import CompilationMode
from vllm_omni.diffusion.attention.contracts import MethodCapabilities

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

logger = init_logger(__name__)


def _avoid_device_sync(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and (torch.cuda.is_current_stream_capturing() or torch.cuda.get_sync_debug_mode() != 0)


try:
    import flashinfer
    from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

    HAS_FLASHINFER = True
except Exception as e:
    HAS_FLASHINFER = False
    logger.warning(
        "FlashInfer is unavailable; FLASHINFER_ATTN backend will not work. Reason: %s",
        e,
    )


# --- Unified fullgraph boundary --------------------------------------------
#
# torch.compile(fullgraph=True) cannot trace FlashInfer's wrapper path: the
# plan/run helpers are @torch.compiler.disable'd (a hard error under
# fullgraph) and they reach functools.cache'd module loaders that open cubin
# files. The single boundary op below makes every configuration opaque:
# Dynamo sees one custom op, while optional all-keep mask elision, the mask
# reject/SDPA-fallback decisions, the wrapper plan/run, and fp8 value
# quantization all execute eagerly inside its body.
#
# Per-instance state travels as a CPU int64 token TENSOR, not an int: a
# Python int argument would be baked into each compiled graph as a literal
# guard (one graph per attention instance, until Dynamo's recompile limit
# aborts), while a tensor is an ordinary graph input that equivalent
# instances share. The token is read back to a handle only inside the op.
_IMPL_REGISTRY: weakref.WeakValueDictionary[int, FlashInferAttentionImpl] = weakref.WeakValueDictionary()
_IMPL_HANDLE_COUNTER = itertools.count(1)


if HAS_TRITON:

    @triton.jit
    def _copy_strided_rows_kernel(src_ptr, dst_ptr, src_row_stride, row_size: tl.constexpr, block: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        columns = tl.arange(0, block)
        for start in tl.static_range(0, row_size, block):
            mask = start + columns < row_size
            values = tl.load(src_ptr + row * src_row_stride + start + columns, mask=mask)
            tl.store(dst_ptr + row * row_size + start + columns, values, mask=mask)


def _dense_tokens(x: torch.Tensor) -> torch.Tensor:
    """Contiguous copy of a [tokens, heads, dim] tensor."""
    if x.is_contiguous():
        return x
    tokens, heads, dim = x.shape
    if not (HAS_TRITON and x.is_cuda and x.stride(2) == 1 and x.stride(1) == dim and tokens):
        return x.contiguous()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _copy_strided_rows_kernel[(tokens,)](x, out, x.stride(0), heads * dim, block=2048, num_warps=8)
    return out


def _register_impl_for_boundary_op(impl: FlashInferAttentionImpl) -> int:
    handle = next(_IMPL_HANDLE_COUNTER)
    _IMPL_REGISTRY[handle] = impl
    return handle


def _lookup_impl_for_boundary_op(handle: int) -> FlashInferAttentionImpl:
    try:
        return _IMPL_REGISTRY[handle]
    except KeyError:
        raise RuntimeError(
            f"FLASHINFER_ATTN impl handle {handle} is no longer alive; the "
            "attention impl was garbage-collected while its handle was still "
            "reachable from a compiled graph"
        ) from None


if not hasattr(torch.ops.vllm_omni, "flashinfer_attention"):

    @torch.library.custom_op(
        "vllm_omni::flashinfer_attention",
        mutates_args=(),
    )
    def _flashinfer_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None,
        impl_token: torch.Tensor,
    ) -> torch.Tensor:
        impl = _lookup_impl_for_boundary_op(int(impl_token))
        # All-keep elision runs before causal/cute-dsl rejections (when device
        # syncs are allowed) so an all-keep mask behaves like no mask there.
        # Non-causal fa2/fa3 skip elision to avoid per-call D2H syncs and keep
        # masked CUDA graph plans stable across replays.
        custom_mask = None
        sdpa_reason: str | None = None
        if attn_mask is not None:
            try:
                custom_mask = impl._pack_mask_for_flashinfer(
                    attn_mask,
                    batch_size=query.shape[0],
                    qo_len=query.shape[1],
                    kv_len=key.shape[1],
                    allow_elide=impl.causal or impl.flashinfer_backend == "cute-dsl",
                )
            except ValueError:
                if impl.backend_explicit:
                    raise
                sdpa_reason = "attn_mask is not a FlashInfer boolean custom_mask"
            if custom_mask is not None and impl.causal:
                if impl.backend_explicit:
                    raise ValueError(
                        "FLASHINFER_ATTN does not support causal=True together with an explicit custom mask."
                    )
                sdpa_reason = "causal=True with a custom mask"
            if custom_mask is not None and impl.flashinfer_backend == "cute-dsl":
                if impl.backend_explicit:
                    raise ValueError(
                        "FLASHINFER_ATTN cute-dsl backend does not support custom masks. "
                        "Select TORCH_SDPA or a FlashInfer backend that accepts custom_mask."
                    )
                sdpa_reason = "cute-dsl does not support custom masks"
        if sdpa_reason is not None:
            # SDPAImpl only consumes metadata.attn_mask, so reconstructing the
            # metadata from the raw mask is equivalent to the pre-boundary
            # fallback, which passed the caller's metadata through.
            return impl._sdpa_for_unsupported_mask(
                query,
                key,
                value,
                AttentionMetadata(attn_mask=attn_mask),
                sdpa_reason,
            ).contiguous()
        return impl._run_batch_prefill(query, key, value, custom_mask)

    @_flashinfer_attention_op.register_fake
    def _flashinfer_attention_fake(
        query,
        key,
        value,
        attn_mask,
        impl_token,
    ):
        # Shape-only: never reads the mask contents or the impl registry.
        return query.new_empty(query.shape[0], query.shape[1], query.shape[2], value.shape[-1])


_flashinfer_attention_op = torch.ops.vllm_omni.flashinfer_attention


if not hasattr(torch.ops.vllm_omni, "flashinfer_selected_attention"):

    @torch.library.custom_op("vllm_omni::flashinfer_selected_attention", mutates_args=())
    def _flashinfer_selected_attention_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        indices: torch.Tensor,
        counts: torch.Tensor,
        scale: float,
        block_q: int,
        block_kv: int,
        implementation: str,
    ) -> torch.Tensor:
        return FlashInferSparseAdapter._run(
            query, key, value, indices, counts, scale, (block_q, block_kv), implementation
        )

    @_flashinfer_selected_attention_op.register_fake
    def _flashinfer_selected_attention_fake(
        query, key, value, indices, counts, scale, block_q, block_kv, implementation
    ):
        return query.new_empty((*query.shape[:-1], value.shape[-1]))


_flashinfer_selected_attention_op = torch.ops.vllm_omni.flashinfer_selected_attention


class FlashInferSparseAdapter(BlockSparseAdapter):
    """MHA selected-block execution through FlashInfer's variable-block API.

    This API permits a different pattern per KV head, not per grouped query
    head. Reject GQA/MQA rather than changing selections or replicating K/V.
    Plans and workspaces are invocation-local: planning consumes the current
    selection on every call, including calls inside an opaque compiled op.
    """

    provider = "FLASHINFER_ATTN"
    compilation_mode = CompilationMode.CUSTOM_OP

    @staticmethod
    @cache
    def _load_api():
        import flashinfer
        from flashinfer.sparse import VariableBlockSparseAttentionWrapper

        return VariableBlockSparseAttentionWrapper, flashinfer.__version__

    @staticmethod
    def validate_selection(implementation: str, head_size: int) -> None:
        """Let FlashInfer determine which implementation IDs and head sizes it supports."""

    def prepare(
        self,
        implementation: str,
        head_size: int,
        num_heads: int,
        num_kv_heads: int,
        device: torch.device,
        block_size: tuple[int, int],
    ) -> None:
        if device.type != "cuda":
            raise ValueError("FlashInfer block-sparse attention requires CUDA")
        if num_heads != num_kv_heads:
            raise ValueError("FlashInfer variable-block adapter requires MHA; per-query-head GQA/MQA is unsupported")
        _, self.dependency_version = self._load_api()
        self.implementation = implementation
        self.kernel_variant = f"flashinfer_variable_{implementation}"

    def validate_inputs(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> None:
        if query.shape[2] != key.shape[2]:
            raise ValueError("FlashInfer variable-block adapter requires MHA; per-query-head GQA/MQA is unsupported")
        if value.shape[-1] != query.shape[-1]:
            raise ValueError("FlashInfer variable-block adapter requires equal Q/K/V head dimensions")

    @classmethod
    def _run(cls, query, key, value, indices, counts, scale, block_size, implementation):
        wrapper_cls, _ = cls._load_api()
        batch, query_length, heads, head_size = query.shape
        key_length = key.shape[1]
        block_q, block_kv = block_size
        query_blocks = (query_length + block_q - 1) // block_q
        key_blocks = (key_length + block_kv - 1) // block_kv
        active = torch.arange(indices.shape[-1], device=query.device) < counts[..., None]
        columns = torch.where(active, indices, key_blocks).long()
        mask = torch.zeros(*counts.shape, key_blocks + 1, device=query.device, dtype=torch.bool)
        mask.scatter_(-1, columns, True)
        mask = mask[..., :key_blocks].reshape(batch * heads, query_blocks, key_blocks).contiguous()

        def block_lengths(length, width, blocks):
            sizes = (length - torch.arange(blocks, device=query.device, dtype=torch.int32) * width).clamp(max=width)
            return sizes.expand(batch * heads, blocks).contiguous()

        packed = [t.permute(0, 2, 1, 3).reshape(batch * heads, t.shape[1], head_size) for t in (query, key, value)]
        workspace = torch.empty(128 * 1024 * 1024, device=query.device, dtype=torch.uint8)
        wrapper = wrapper_cls(workspace, backend=implementation)
        wrapper.plan(
            mask,
            block_lengths(query_length, block_q, query_blocks),
            block_lengths(key_length, block_kv, key_blocks),
            batch * heads,
            batch * heads,
            head_size,
            causal=False,
            sm_scale=scale,
            q_data_type=query.dtype,
            kv_data_type=key.dtype,
            non_blocking=False,
        )
        result = wrapper.run(*packed)
        return result.reshape(batch, heads, query_length, head_size).permute(0, 2, 1, 3).contiguous()

    def execute(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        selection: BlockSelection,
        scale: float,
        block_size: tuple[int, int],
    ) -> torch.Tensor:
        self.validate_inputs(query, key, value)
        return _flashinfer_selected_attention_op(
            query, key, value, selection.indices, selection.counts, scale, *block_size, self.implementation
        )


class FlashInferAttentionBackend(AttentionBackend):
    strategy_capabilities = MethodCapabilities(local_execution=True)
    accept_output_buffer: bool = True
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def get_block_sparse_adapter(cls) -> type[FlashInferSparseAdapter]:
        return FlashInferSparseAdapter

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        # fa2/fa3 batch-prefill accept boolean custom masks. cute-dsl does not:
        # automatic platform selection may fall back to SDPA, but an explicit
        # FLASHINFER_ATTN config must not be advertised as mask-capable.
        requested = "auto"
        quant = getattr(attention_spec, "quant", None) if attention_spec is not None else None
        requested_backend = getattr(quant, "flashinfer_backend", None)
        if requested_backend:
            requested = requested_backend
        backend = FlashInferAttentionImpl._select_backend(requested)
        if backend == "cute-dsl":
            return attention_spec is None
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        # FlashInfer dense prefill is well-tested for these head_dims on
        # Ampere/Hopper/Blackwell. Covers the dominant diffusion DiT shapes
        # (SD3 = 64, Flux/HV/Wan = 128, joint-attn = 256).
        return [64, 128, 256]

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_ATTN"

    @staticmethod
    def get_impl_cls() -> type[FlashInferAttentionImpl]:
        return FlashInferAttentionImpl


class FlashInferAttentionImpl(AttentionImpl):
    _QK_DTYPES = {torch.float16, torch.bfloat16}
    _VO_DTYPES = {torch.float16, torch.bfloat16, torch.float8_e4m3fn}

    @dataclass(frozen=True)
    class _WrapperPlanKey:
        batch_size: int
        qo_len: int
        kv_len: int
        num_q_heads: int
        num_kv_heads: int
        head_dim_qk: int
        head_dim_k: int
        head_dim_vo: int
        q_dtype: torch.dtype
        k_dtype: torch.dtype
        v_dtype: torch.dtype
        o_dtype: torch.dtype
        causal: bool
        softmax_scale: float
        has_custom_mask: bool

    @dataclass
    class _CapturedPlanState:
        wrapper: object
        qo_indptr: torch.Tensor | None
        kv_indptr: torch.Tensor | None
        mask_indptr: torch.Tensor | None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        backend_kwargs = backend_kwargs or {}
        quant = backend_kwargs.get("quant") or {}
        self.dtype_qk = self._check_dtype(quant.get("dtype_qk"), "dtype_qk", self._QK_DTYPES)
        self.dtype_vo = self._check_dtype(quant.get("dtype_vo"), "dtype_vo", self._VO_DTYPES)
        requested_backend = quant.get("flashinfer_backend", "auto")
        # Set when AttentionConfig (or --diffusion-attention-backend) selected
        # FLASHINFER_ATTN. Cute-dsl custom-mask SDPA is automatic-only.
        self.backend_explicit = bool(extra_impl_args.get("backend_explicit", False))
        self._sdpa_fallback: SDPAImpl | None = None

        if not HAS_FLASHINFER:
            raise ImportError("FLASHINFER_ATTN backend requires flashinfer")

        self._check_flashinfer_version()

        self.flashinfer_backend = self._select_backend(requested_backend, device=self.device)

        workspace_size = 0 if self.flashinfer_backend == "cute-dsl" else 128 * 1024 * 1024
        self._workspace = torch.empty(
            workspace_size,
            device=self.device,
            dtype=torch.uint8,
        )
        self._wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            self._workspace,
            kv_layout="NHD",
            backend=self.flashinfer_backend,
        )
        self._op_handle = _register_impl_for_boundary_op(self)
        # Tensor form of _op_handle for the boundary-op call site: an int would
        # become a per-instance literal guard in compiled graphs. CPU on
        # purpose — the op reads it back with a cheap host-side item().
        self._op_token = torch.tensor(self._op_handle, dtype=torch.int64, device="cpu")
        self._qo_indptr: torch.Tensor | None = None
        self._kv_indptr: torch.Tensor | None = None
        self._mask_indptr: torch.Tensor | None = None
        self._pack_bit_weights = 1 << torch.arange(8, device=self.device, dtype=torch.uint8)
        self._plan_key: FlashInferAttentionImpl._WrapperPlanKey | None = None
        self._captured_wrappers: dict[
            FlashInferAttentionImpl._WrapperPlanKey,
            FlashInferAttentionImpl._CapturedPlanState,
        ] = {}

        if self.dtype_qk is not None or self.dtype_vo is not None:
            logger.info_once(
                "FLASHINFER_ATTN dtype override: Q/K=%s, V=%s.",
                self.dtype_qk,
                self.dtype_vo,
            )

        logger.info_once(
            "FLASHINFER_ATTN initialized backend=%s on %s.",
            self.flashinfer_backend,
            self.device,
        )

    def _check_flashinfer_version(self) -> None:
        if self.dtype_qk == self.dtype_vo:
            return
        try:
            flashinfer_version = Version(flashinfer.__version__)
        except (AttributeError, InvalidVersion):
            return
        if flashinfer_version <= Version("0.6.15"):
            raise RuntimeError(
                f"FlashInfer {flashinfer_version} is too old for reliable mixed "
                f"QK/V dtype attention (Q/K={self.dtype_qk}, V={self.dtype_vo}); "
                "install flashinfer >= 0.6.16rc1."
            )

    @staticmethod
    def _select_backend(requested_backend: str, device: torch.device | None = None) -> str:
        if requested_backend != "auto":
            return requested_backend
        try:
            major, _minor = (
                torch.cuda.get_device_capability(device) if device is not None else torch.cuda.get_device_capability()
            )
        except Exception:
            return "fa2"
        match major:
            # cute-dsl uses tcgen05, which SM 12.x (consumer Blackwell) lacks.
            case 10 | 11:
                return "cute-dsl"
            case 9:
                return "fa3"
            case _:
                return "fa2"

    @classmethod
    def _check_dtype(
        cls,
        dtype: torch.dtype | str | None,
        option_name: str,
        allowed: set[torch.dtype],
    ) -> torch.dtype | None:
        if dtype is None:
            return None
        if isinstance(dtype, str):
            dtype = torch.float8_e4m3fn if dtype == "fp8_e4m3" else getattr(torch, dtype)
        if dtype not in allowed:
            choices = ", ".join(sorted(str(item) for item in allowed))
            raise ValueError(f"Unsupported {option_name}={dtype}; expected one of: {choices}")
        return dtype

    @staticmethod
    def _per_tensor_quantize(
        tensor: torch.Tensor,
        to_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | float]:
        if torch.finfo(to_dtype).bits == 8:
            scale_tensor = tensor.abs().amax().float().clamp_min(1e-6) / torch.finfo(to_dtype).max
            tensor = (tensor.float() * torch.reciprocal(scale_tensor)).to(to_dtype)
            return tensor, scale_tensor
        return tensor.to(to_dtype), 1.0

    @staticmethod
    def _validated_mask_view(
        attn_mask: torch.Tensor,
        batch_size: int,
        qo_len: int,
        kv_len: int,
    ) -> torch.Tensor:
        """Validate a diffusion attn_mask against the target shape and return
        its broadcastable (collapsed) view without reading its contents.

        Called by ``_pack_mask_for_flashinfer`` inside the boundary op (the
        reject/fallback decisions share the packed result).
        """
        if attn_mask.dtype != torch.bool:
            # Additive masks (0 / -inf / -1e4 / finfo.min) cannot be faithfully
            # reduced to a boolean keep-mask here; SDPA handles them correctly.
            raise ValueError(f"non-boolean attn_mask (dtype={attn_mask.dtype}); FlashInfer custom_mask is boolean-only")
        # Diffusion masks arrive as (B,kv), (qo,kv), (1,1,kv), (B,1,1,kv),
        # (B,1,qo,kv), or (B,H,qo,kv). The mask is identical across heads, so
        # collapse the head dim, but keep a real batch dim — indexing mask[0]
        # would reuse sample 0's padding for every sample (wrong under CFG /
        # mixed lengths). A 2D (B,kv) mask is a per-sample key-padding mask.
        mask = attn_mask
        if mask.dim() == 4:
            mask = mask[:, 0]  # (B, qo|1, kv)
        if mask.dim() == 2 and mask.shape == (batch_size, kv_len):
            mask = mask.unsqueeze(1)  # (B, 1, kv)
        if mask.dim() == 3 and mask.shape[0] == 1:
            mask = mask[0]  # (qo|1, kv) — shared across the batch
        try:
            if mask.dim() >= 3:
                return mask.broadcast_to((batch_size, qo_len, kv_len))
            return mask.broadcast_to((qo_len, kv_len))
        except RuntimeError as e:
            raise ValueError(
                f"attn_mask shape {tuple(attn_mask.shape)} cannot broadcast to "
                f"(batch={batch_size}, qo_len={qo_len}, kv_len={kv_len})"
            ) from e

    @staticmethod
    def _pack_mask_for_flashinfer(
        attn_mask: torch.Tensor,
        batch_size: int,
        qo_len: int,
        kv_len: int,
        *,
        allow_elide: bool = True,
    ) -> torch.Tensor | None:
        """Convert a diffusion-style attn_mask into the boolean form
        FlashInfer's ``custom_mask`` expects (``True`` = keep).

        Returns either ``(qo_len, kv_len)`` (shared across the batch) or
        ``(batch_size, qo_len, kv_len)`` (per-sample), or ``None`` when
        all-keep elision is enabled and safe (no forbidden CUDA host sync).
        Only boolean masks are handled here; additive/float masks and shape
        mismatches raise ``ValueError`` because an explicitly selected backend
        must not silently switch to SDPA.
        """
        # ``mask.all()`` below is content-dependent and synchronizes CUDA
        # masks back to the host, so skip it when elision is disabled or when
        # CUDA stream capture / sync-debug mode forbids device-to-host syncs.
        mask = FlashInferAttentionImpl._validated_mask_view(attn_mask, batch_size, qo_len, kv_len)
        if allow_elide and not _avoid_device_sync(mask) and mask.all():
            return None
        # ``broadcast_to`` returns a non-contiguous view; materialize for the
        # kernel, which reads from GPU memory directly.
        return mask.contiguous()

    @torch.compiler.disable
    def _plan_wrapper(
        self,
        key: _WrapperPlanKey,
        flat_mask: torch.Tensor | None = None,
        packed_custom_mask: torch.Tensor | None = None,
    ) -> None:
        plan_kwargs = {}
        if packed_custom_mask is not None:
            plan_kwargs["packed_custom_mask"] = packed_custom_mask
        self._wrapper.plan(
            self._qo_indptr,
            self._kv_indptr,
            key.num_q_heads,
            key.num_kv_heads,
            key.head_dim_qk,
            head_dim_vo=key.head_dim_vo,
            custom_mask=flat_mask,
            causal=key.causal,
            sm_scale=key.softmax_scale,
            q_data_type=key.q_dtype,
            # FlashInfer versions newer than 0.6.15 can dispatch K and V with
            # independent runtime dtypes even though plan() names this K/V.
            kv_data_type=key.k_dtype,
            o_data_type=key.o_dtype,
            **plan_kwargs,
        )

    @torch.compiler.disable
    def _make_indptr(self, batch_size: int, sequence_length: int) -> torch.Tensor:
        indptr = (
            torch.arange(
                batch_size + 1,
                device="cpu",
                dtype=torch.int32,
            )
            * sequence_length
        )
        if self.device.type == "cuda" and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            indptr = indptr.pin_memory()
        return indptr

    def _get_pack_bit_weights(self, device: torch.device) -> torch.Tensor:
        weights = getattr(self, "_pack_bit_weights", None)
        if weights is None or weights.device != device:
            weights = 1 << torch.arange(8, device=device, dtype=torch.uint8)
            self._pack_bit_weights = weights
        return weights

    def _pack_bool_mask_bits(self, custom_mask: torch.Tensor, batch_size: int) -> torch.Tensor:
        if custom_mask.device != self.device:
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise ValueError("FLASHINFER_ATTN cannot move custom_mask during CUDA graph capture")
            custom_mask = custom_mask.to(self.device, non_blocking=True)
        mask_dim = custom_mask.dim()
        if mask_dim == 2:
            flat_mask = custom_mask.reshape(1, -1)
        elif mask_dim == 3:
            flat_mask = custom_mask.reshape(batch_size, -1)
        else:
            raise ValueError(f"custom_mask must have 2 or 3 dimensions, got {mask_dim}")
        pad = (-flat_mask.shape[1]) % 8
        if pad:
            flat_mask = torch.nn.functional.pad(flat_mask, (0, pad), value=False)
        flat_mask = flat_mask.reshape(-1, 8)
        packed = (flat_mask * self._get_pack_bit_weights(flat_mask.device)).sum(dim=-1, dtype=torch.uint8)
        return packed.repeat(batch_size) if mask_dim == 2 else packed

    def _is_flashinfer_wrapper(self) -> bool:
        wrapper_cls = globals().get("BatchPrefillWithRaggedKVCacheWrapper")
        return HAS_FLASHINFER and wrapper_cls is not None and isinstance(self._wrapper, wrapper_cls)

    def _can_update_packed_mask_in_place(self, packed_mask: torch.Tensor) -> bool:
        buf = getattr(self._wrapper, "_custom_mask_buf", None)
        return (
            isinstance(buf, torch.Tensor)
            and buf.device == packed_mask.device
            and buf.dtype == packed_mask.dtype
            and buf.shape == packed_mask.shape
        )

    def _get_captured_wrappers(self) -> dict[_WrapperPlanKey, _CapturedPlanState]:
        captured = getattr(self, "_captured_wrappers", None)
        if captured is None:
            captured = {}
            self._captured_wrappers = captured
        return captured

    def _pin_current_wrapper(self, key: _WrapperPlanKey) -> None:
        if self._is_flashinfer_wrapper() and self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            self._get_captured_wrappers()[key] = self._CapturedPlanState(
                wrapper=self._wrapper,
                qo_indptr=self._qo_indptr,
                kv_indptr=self._kv_indptr,
                mask_indptr=getattr(self, "_mask_indptr", None),
            )

    def _plan_flashinfer_masked(
        self,
        key: _WrapperPlanKey,
        custom_mask: torch.Tensor,
        *,
        allow_in_place: bool,
    ) -> None:
        packed_mask = self._pack_bool_mask_bits(custom_mask, key.batch_size)
        if allow_in_place and self._can_update_packed_mask_in_place(packed_mask):
            self._wrapper._custom_mask_buf.copy_(packed_mask)
            return
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FLASHINFER_ATTN cannot plan a new attention shape during CUDA graph capture; "
                "run at least one eager warmup forward with the same shape and mask presence before capturing."
            )
        self._plan_wrapper(key, packed_custom_mask=packed_mask)
        # FlashInfer's plan(packed_custom_mask=...) computes element-unit
        # mask_indptr, while the prefill kernel indexes uint8 masks in bytes
        # (ceil(qo_len * kv_len / 8) per batch entry).
        self._mask_indptr = self._make_indptr(key.batch_size, (key.qo_len * key.kv_len + 7) // 8)
        self._wrapper._mask_indptr_buf = self._mask_indptr.to(self.device, non_blocking=True)

    def _ensure_plan(
        self,
        key: _WrapperPlanKey,
        custom_mask: torch.Tensor | None,
    ) -> None:
        key_changed = key != self._plan_key
        if not key_changed:
            if custom_mask is None:
                self._pin_current_wrapper(key)
                return
            if self._is_flashinfer_wrapper():
                self._plan_flashinfer_masked(key, custom_mask, allow_in_place=True)
                self._pin_current_wrapper(key)
                return
            if custom_mask.dim() == 2:
                custom_mask = custom_mask.unsqueeze(0).expand(key.batch_size, -1, -1)
            flat_mask = custom_mask.contiguous().view(-1)
            self._plan_wrapper(key, flat_mask=flat_mask)
            return

        captured = self._get_captured_wrappers()
        state = captured.get(key)
        if state is not None:
            self._wrapper = state.wrapper
            self._qo_indptr = state.qo_indptr
            self._kv_indptr = state.kv_indptr
            self._mask_indptr = state.mask_indptr
            self._plan_key = key
            if custom_mask is not None and self._is_flashinfer_wrapper():
                self._plan_flashinfer_masked(key, custom_mask, allow_in_place=True)
            return

        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FLASHINFER_ATTN cannot plan a new attention shape during CUDA graph capture; "
                "run at least one eager warmup forward with the same shape and mask presence before capturing."
            )

        self._plan_key = None
        # Keep wrappers bound to resident CUDA graphs immutable; allocate a new
        # wrapper sharing the transient float workspace instead of overwriting
        # captured plan metadata and indptr/mask buffers.
        if self._is_flashinfer_wrapper() and any(state.wrapper is self._wrapper for state in captured.values()):
            self._wrapper = BatchPrefillWithRaggedKVCacheWrapper(
                self._workspace,
                kv_layout="NHD",
                backend=self.flashinfer_backend,
            )
        self._qo_indptr = self._make_indptr(key.batch_size, key.qo_len)
        self._kv_indptr = self._make_indptr(key.batch_size, key.kv_len)
        self._mask_indptr = None
        if self._is_flashinfer_wrapper():
            if custom_mask is not None:
                self._plan_flashinfer_masked(key, custom_mask, allow_in_place=False)
            else:
                # FlashInfer's unmasked plan() leaves prior mask buffers intact.
                self._wrapper._custom_mask_buf = None
                self._wrapper._mask_indptr_buf = None
                self._plan_wrapper(key)
        else:
            if custom_mask is not None and custom_mask.dim() == 2:
                custom_mask = custom_mask.unsqueeze(0).expand(key.batch_size, -1, -1)
            flat_mask = custom_mask.contiguous().view(-1) if custom_mask is not None else None
            self._plan_wrapper(key, flat_mask=flat_mask)
        self._plan_key = key

    def _run_batch_prefill(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        custom_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if query.device != self.device or key.device != self.device or value.device != self.device:
            raise ValueError(
                "FLASHINFER_ATTN inputs must remain on the layer initialization "
                f"device {self.device}; got Q={query.device}, K={key.device}, "
                f"V={value.device}"
            )

        batch_size, qo_len, num_q_heads, head_dim_qk = query.shape
        kv_len = key.shape[1]
        num_kv_heads = key.shape[2]
        head_dim_k = key.shape[3]
        head_dim_vo = value.shape[3]

        q = query.reshape(batch_size * qo_len, num_q_heads, head_dim_qk)
        k = key.reshape(batch_size * kv_len, num_kv_heads, head_dim_k)
        v = value.reshape(batch_size * kv_len, num_kv_heads, head_dim_vo)
        if self.flashinfer_backend == "cute-dsl":
            q, k, v = _dense_tokens(q), _dense_tokens(k), _dense_tokens(v)
        q, q_scale = self._per_tensor_quantize(q, self.dtype_qk or q.dtype)
        k, k_scale = self._per_tensor_quantize(k, self.dtype_qk or k.dtype)
        v, v_scale = self._per_tensor_quantize(v, self.dtype_vo or v.dtype)

        self._ensure_plan(
            FlashInferAttentionImpl._WrapperPlanKey(
                batch_size=batch_size,
                qo_len=qo_len,
                kv_len=kv_len,
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_k=head_dim_k,
                head_dim_vo=head_dim_vo,
                q_dtype=q.dtype,
                k_dtype=k.dtype,
                v_dtype=v.dtype,
                o_dtype=query.dtype,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                has_custom_mask=custom_mask is not None,
            ),
            custom_mask,
        )
        out = self._run_wrapper(q, k, v, q_scale, k_scale, v_scale)
        out = out.reshape(batch_size, qo_len, num_q_heads, head_dim_vo)
        return out.to(query.dtype) if out.dtype != query.dtype else out

    @torch.compiler.disable
    def _run_wrapper(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_scale: torch.Tensor | float,
        k_scale: torch.Tensor | float,
        v_scale: torch.Tensor | float,
    ) -> torch.Tensor:
        v_scale_tensor = isinstance(v_scale, torch.Tensor)
        try:
            out = self._wrapper.run(
                query,
                key,
                value,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=1.0 if v_scale_tensor else v_scale,
            )
        except NotImplementedError as _:
            # Older FlashInfer does not route scales for CuTeDSL backends.
            # Apply some scales manually.
            if (
                isinstance(q_scale, torch.Tensor)
                or isinstance(k_scale, torch.Tensor)
                or q_scale != 1.0
                or k_scale != 1.0
            ):
                raise NotImplementedError("FlashInfer/CuTeDSL backend doesn't support quantizing QK into FP8 yet.")
            out = self._wrapper.run(query, key, value)
            if not v_scale_tensor and v_scale is not None and v_scale != 1.0:
                out = out * v_scale
        if v_scale_tensor:
            out = out * v_scale
        return out

    def _sdpa_for_unsupported_mask(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        reason: str,
    ) -> torch.Tensor:
        from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl

        # Dynamo cannot trace logging calls; skip them inside compiled code so
        # the fallback stays fullgraph-transparent.
        if not torch.compiler.is_compiling():
            logger.warning_once("FLASHINFER_ATTN falling back to SDPA: %s", reason)
        fallback = self._sdpa_fallback
        if fallback is None:
            fallback = SDPAImpl(
                num_heads=query.shape[2],
                head_size=query.shape[3],
                softmax_scale=self.softmax_scale,
                causal=self.causal,
            )
            # Cache only outside compilation: under Dynamo the impl is a
            # closed-over constant and eager-side caching already covers the
            # repeated-call win.
            if not torch.compiler.is_compiling():
                self._sdpa_fallback = fallback
        return fallback.forward_cuda(query, key, value, attn_metadata)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if not HAS_FLASHINFER:
            raise ImportError(
                "FLASHINFER_ATTN backend requires flashinfer. "
                "Install it or set DIFFUSION_ATTENTION_BACKEND to another backend."
            )

        # Explicit FLASHINFER_ATTN must not silently switch away from the
        # requested kernel. Automatic platform selection (Blackwell cute-dsl)
        # may use SDPA for masks that this FlashInfer variant cannot run.
        #
        # The mask's *contents* (the all-keep elision and the dependent
        # causal/cute-dsl reject-or-fallback decisions) and the wrapper
        # plan/run execute inside the opaque boundary op, preserving the
        # pre-compile eager semantics.
        raw_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        valid_kv_length = attn_metadata.extra.get("valid_kv_length") if attn_metadata is not None else None
        if raw_mask is None and isinstance(valid_kv_length, int) and valid_kv_length < key.shape[1]:
            if valid_kv_length <= 0:
                raise ValueError(f"valid_kv_length must be positive, got {valid_kv_length}")
            key = key[:, :valid_kv_length]
            value = value[:, :valid_kv_length]
        return _flashinfer_attention_op(
            query,
            key,
            value,
            raw_mask,
            self._op_token,
        )
