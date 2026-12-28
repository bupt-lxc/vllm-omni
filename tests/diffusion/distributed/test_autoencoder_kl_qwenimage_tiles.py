# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLQwenImage

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_qwenimage import (
    DistributedAutoencoderKLQwenImage,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_qwen_vae(cls):
    return cls(
        base_dim=4,
        z_dim=2,
        dim_mult=[1, 2],
        num_res_blocks=1,
        temperal_downsample=[True],
        input_channels=4,
        latents_mean=[0, 0],
        latents_std=[1, 1],
    ).eval()


def test_qwen_tiles_reassemble_seven_rgba_images_with_partial_edges():
    vae = DistributedAutoencoderKLQwenImage.__new__(DistributedAutoencoderKLQwenImage)
    torch.nn.Module.__init__(vae)
    vae.register_parameter("test_weight", torch.nn.Parameter(torch.empty(0)))
    vae.encoder = torch.nn.Identity()
    vae.decoder = torch.nn.Identity()
    vae.spatial_compression_ratio = 2
    vae.tile_sample_min_height = 4
    vae.tile_sample_min_width = 4
    vae.tile_sample_stride_height = 2
    vae.tile_sample_stride_width = 2
    source = torch.arange(7 * 4 * 1 * 3 * 5, dtype=torch.float32).reshape(7, 4, 1, 3, 5)

    tasks, grid = vae.tile_split(source)
    assert grid.grid_shape == (3, 5)
    assert tasks[-1].tensor[0].shape == (7, 4, 1, 1, 1)
    decoded = {
        task.grid_coord: task.tensor[0].repeat_interleave(2, dim=3).repeat_interleave(2, dim=4) for task in tasks
    }

    result = vae.tile_merge(decoded, grid)
    assert result.shape == (7, 4, 1, 6, 10)
    torch.testing.assert_close(result, source.repeat_interleave(2, dim=3).repeat_interleave(2, dim=4))


def test_qwen_tile_exec_preserves_causal_frames_and_clears_cache():
    torch.manual_seed(7)
    reference = _make_qwen_vae(AutoencoderKLQwenImage)
    vae = _make_qwen_vae(DistributedAutoencoderKLQwenImage)
    vae.load_state_dict(reference.state_dict())
    reference.enable_tiling()
    latents = torch.randn(1, 2, 2, 3, 3)
    tasks, _ = vae.tile_split(latents)
    assert len(tasks) == 1

    with torch.no_grad():
        expected = reference.tiled_decode(latents).sample
        actual = vae.tile_exec(tasks[0])

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert vae._feat_map and all(value is None for value in vae._feat_map)


def test_qwen_tile_exec_clears_cache_when_decoder_raises():
    torch.manual_seed(11)
    vae = _make_qwen_vae(DistributedAutoencoderKLQwenImage)
    latents = torch.randn(1, 2, 2, 3, 3)
    tasks, _ = vae.tile_split(latents)
    calls = 0

    def fail_on_second_frame(module, inputs):
        nonlocal calls
        calls += 1
        if calls == 2:
            assert any(value is not None for value in vae._feat_map)
            raise RuntimeError("injected frame-two decoder failure")

    hook = vae.decoder.register_forward_pre_hook(fail_on_second_frame)
    try:
        with torch.no_grad(), pytest.raises(RuntimeError, match="frame-two decoder failure"):
            vae.tile_exec(tasks[0])
    finally:
        hook.remove()

    assert calls == 2
    assert vae._feat_map and all(value is None for value in vae._feat_map)
