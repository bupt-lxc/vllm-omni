# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fastpath_forwards
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_encoder_fastpath,
    install_wan_vae_fastpath,
)
from vllm_omni.diffusion.models.qwen_image.autoencoder_kl_qwenimage import AutoencoderKLQwenImage

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_PATHS = ["encode", "decode", "tiled_encode", "tiled_decode"]
_SINGLE_CHUNK_CASES = [
    ("encode", 1),
    ("encode", 4),
    ("tiled_encode", 1),
    ("tiled_encode", 4),
    ("decode", 1),
    ("tiled_decode", 1),
]
_SINGLE_CHUNK_SHAPES = {
    "encode": (2, 4, 1, 4, 4),
    "decode": (2, 4, 1, 16, 16),
    "tiled_encode": (2, 4, 1, 5, 5),
    "tiled_decode": (2, 4, 1, 20, 20),
}
_MULTIFRAME_SHAPES = {
    "encode": (2, 4, 3, 4, 4),
    "decode": (2, 4, 3, 16, 16),
    "tiled_encode": (2, 4, 3, 5, 5),
    "tiled_decode": (2, 4, 3, 20, 20),
}


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _make_vae():
    torch.manual_seed(0)
    return AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, True],
        input_channels=4,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
    )


def _enable_tiling(vae):
    vae.enable_tiling(
        tile_sample_min_height=16,
        tile_sample_min_width=16,
        tile_sample_stride_height=12,
        tile_sample_stride_width=12,
    )


def _input_for_path(path, frames=1):
    generator = torch.Generator().manual_seed(1)
    if path in ("encode", "tiled_encode"):
        size = 20 if path == "tiled_encode" else 16
        return torch.randn(2, 4, frames, size, size, generator=generator)
    size = 5 if path == "tiled_decode" else 4
    return torch.randn(2, 4, frames, size, size, generator=generator)


def _run_path(vae, path, value):
    if path in ("encode", "tiled_encode"):
        return vae.encode(value).latent_dist.mode()
    return vae.decode(value).sample


def _wrap_coder_forwards(monkeypatch, vae):
    caches = []
    state = {"inject_cache": False}
    for name in ("encoder", "decoder"):
        module = getattr(vae, name)
        num_convs = vae._cached_conv_counts[name]

        def forward(
            x,
            feat_cache=None,
            feat_idx=None,
            _forward=module.forward,
            _num_convs=num_convs,
            **kwargs,
        ):
            if state["inject_cache"]:
                feat_cache, feat_idx = [None] * _num_convs, [0]
            caches.append(feat_cache)
            return _forward(x, feat_cache=feat_cache, feat_idx=feat_idx, **kwargs)

        monkeypatch.setattr(module, "forward", forward)
    return caches, state


def _cached_tensor_count(feat_cache):
    return sum(isinstance(entry, torch.Tensor) for entry in feat_cache or [])


@pytest.mark.parametrize(("path", "frames"), _SINGLE_CHUNK_CASES)
def test_single_chunk_paths_skip_cache_and_match_reference(monkeypatch, path, frames):
    vae = _make_vae()
    if path.startswith("tiled_"):
        _enable_tiling(vae)
    value = _input_for_path(path, frames)
    caches, state = _wrap_coder_forwards(monkeypatch, vae)
    expected_calls = 4 if path.startswith("tiled_") else 1

    with torch.no_grad():
        output = _run_path(vae, path, value)

    assert tuple(output.shape) == _SINGLE_CHUNK_SHAPES[path]
    assert len(caches) == expected_calls
    assert all(cache is None for cache in caches)
    assert _cached_tensor_count(getattr(vae, "_feat_map", None)) == 0
    assert _cached_tensor_count(getattr(vae, "_enc_feat_map", None)) == 0

    state["inject_cache"] = True
    caches.clear()
    with torch.no_grad():
        reference = _run_path(vae, path, value)

    assert len(caches) == expected_calls
    assert all(_cached_tensor_count(cache) > 0 for cache in caches)
    assert torch.equal(output, reference)


@pytest.mark.parametrize("path", _PATHS)
def test_multiframe_paths_preserve_causal_cache(monkeypatch, path):
    vae = _make_vae()
    if path.startswith("tiled_"):
        _enable_tiling(vae)
    value = _input_for_path(path, frames=5 if path in ("encode", "tiled_encode") else 2)
    module = vae.encoder if "encode" in path else vae.decoder
    original = module.forward
    caches = []
    populated = []

    def forward(*args, **kwargs):
        cache = kwargs.get("feat_cache")
        caches.append(cache)
        output = original(*args, **kwargs)
        if cache is not None:
            populated.append(_cached_tensor_count(cache))
        return output

    monkeypatch.setattr(module, "forward", forward)
    with torch.no_grad():
        output = _run_path(vae, path, value)

    expected_calls = 8 if path.startswith("tiled_") else 2
    assert len(caches) == expected_calls
    assert all(cache is not None for cache in caches)
    assert len(populated) == expected_calls and all(count > 0 for count in populated)
    assert tuple(output.shape) == _MULTIFRAME_SHAPES[path]
    assert all(entry is None for entry in vae._feat_map)
    assert all(entry is None for entry in vae._enc_feat_map)


@pytest.mark.parametrize("path", _PATHS)
def test_multiframe_paths_clear_cache_on_error(monkeypatch, path):
    vae = _make_vae()
    if path.startswith("tiled_"):
        _enable_tiling(vae)
    value = _input_for_path(path, frames=5 if path in ("encode", "tiled_encode") else 2)
    module = vae.encoder if "encode" in path else vae.decoder
    original = module.forward
    calls = 0

    def forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom")
        output = original(*args, **kwargs)
        assert _cached_tensor_count(kwargs.get("feat_cache")) > 0
        return output

    monkeypatch.setattr(module, "forward", forward)
    with pytest.raises(RuntimeError, match="boom"):
        with torch.no_grad():
            _run_path(vae, path, value)

    assert all(entry is None for entry in vae._feat_map)
    assert all(entry is None for entry in vae._enc_feat_map)


def test_single_frame_paths_match_wan_fastpaths(monkeypatch):
    reference = _make_vae()
    encode_input = _input_for_path("encode")
    decode_input = _input_for_path("decode")

    with torch.no_grad():
        expected_encode = _run_path(reference, "encode", encode_input)
        expected_decode = _run_path(reference, "decode", decode_input)

    monkeypatch.setattr(fastpath_forwards, "_kernels_allowed", lambda x: True)
    monkeypatch.setattr(
        fastpath_forwards,
        "_may_defer_conv_bias",
        lambda owner, x: getattr(getattr(owner, fastpath_forwards.CFG_ATTR, None), "channels_last", False),
    )
    calls = []
    original = fastpath_forwards._current_frame_conv2d

    def current_frame_conv2d(*args, **kwargs):
        calls.append(bool(kwargs.get("channels_last")))
        return original(*args, **kwargs)

    monkeypatch.setattr(fastpath_forwards, "_current_frame_conv2d", current_frame_conv2d)
    lossless = copy.deepcopy(reference)
    assert install_wan_vae_fastpath(lossless, level="lossless").installed
    assert install_wan_vae_encoder_fastpath(lossless, level="lossless").installed
    with torch.no_grad():
        assert torch.equal(_run_path(lossless, "encode", encode_input), expected_encode)
        assert torch.equal(_run_path(lossless, "decode", decode_input), expected_decode)
    assert not calls

    channels_last = copy.deepcopy(reference)
    assert install_wan_vae_fastpath(channels_last, level="channels_last").installed
    assert install_wan_vae_encoder_fastpath(channels_last, level="channels_last").installed
    with torch.no_grad():
        torch.testing.assert_close(
            _run_path(channels_last, "encode", encode_input), expected_encode, atol=1e-4, rtol=1e-4
        )
    assert calls and all(calls)
    calls.clear()
    with torch.no_grad():
        torch.testing.assert_close(
            _run_path(channels_last, "decode", decode_input), expected_decode, atol=1e-4, rtol=1e-4
        )
    assert calls and all(calls)
