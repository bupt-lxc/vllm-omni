# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from typing import get_type_hints

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.processing import InputProcessingContext

from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_thinker import (
    MingFlashOmniThinkerProcessingInfo,
)
from vllm_omni.model_executor.models.ming_image.model import MingImageProcessingInfo
from vllm_omni.transformers_utils.configs.ming_flash_omni import BailingMM2Config
from vllm_omni.transformers_utils.processors.ming import (
    MingFlashOmniProcessor,
    MingImageProcessor,
    MingWhisperFeatureExtractor,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _TestInputProcessingContext(InputProcessingContext):
    processor = None
    hf_config = None

    def get_hf_processor(self, typ=None, /, **kwargs):
        return self.processor

    def get_hf_config(self, typ=None):
        return self.hf_config


def _make_tokenizer() -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(WordLevel(vocab={"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")


def _make_info(
    processor,
    *,
    info_cls=MingFlashOmniThinkerProcessingInfo,
    mm_processor_kwargs=None,
):
    mm_config = MultiModalConfig(mm_processor_kwargs=mm_processor_kwargs or {})
    model_config = SimpleNamespace(
        get_multimodal_config=lambda: mm_config, multimodal_config=mm_config, model="ming-test"
    )
    context = _TestInputProcessingContext(model_config, processor.tokenizer)
    object.__setattr__(context, "processor", processor)
    object.__setattr__(context, "hf_config", BailingMM2Config(vision_config={}))
    return info_cls(context)


def _make_processor(video_processor=None):
    return MingFlashOmniProcessor(
        image_processor=Qwen2VLImageProcessor(),
        audio_processor=MingWhisperFeatureExtractor(),
        tokenizer=_make_tokenizer(),
        video_processor=video_processor,
    )


def test_missing_video_processor_kwargs_and_max_tokens():
    processor = _make_processor()
    info = _make_info(processor)

    supported = info.get_supported_mm_processor_kwargs()
    assert supported == {
        "text_kwargs": set(get_type_hints(processor.valid_processor_kwargs)["text_kwargs"].__annotations__),
        "images_kwargs": set(processor.image_processor.valid_kwargs.__annotations__),
        "videos_kwargs": set(processor.image_processor.valid_kwargs.__annotations__),
        "audio_kwargs": set(get_type_hints(processor.valid_processor_kwargs)["audio_kwargs"].__annotations__),
    }
    assert "do_resize" in supported["videos_kwargs"]
    assert supported["videos_kwargs"] is not supported["images_kwargs"]

    image_tokens = info.get_mm_max_tokens_per_item(seq_len=2048, mm_counts={"image": 1})
    combined_tokens = info.get_mm_max_tokens_per_item(
        seq_len=2048,
        mm_counts={"image": 1, "video": 1, "audio": 1},
    )
    assert set(image_tokens) == {"image"}
    assert set(combined_tokens) == {"image", "video", "audio"}
    assert image_tokens["image"] > 0
    assert combined_tokens["image"] == image_tokens["image"]
    assert combined_tokens["video"] > 0
    assert combined_tokens["audio"] == 3000


@pytest.mark.parametrize("image_do_resize", [True, False])
def test_missing_video_processor_video_do_resize_uses_image_processor(image_do_resize):
    processor = _make_processor()
    processor.image_processor.do_resize = image_do_resize
    info = _make_info(processor)
    assert info._get_video_do_resize() is image_do_resize

    expected = not image_do_resize
    for override in ({"do_resize": expected}, {"videos_kwargs": {"do_resize": expected}}):
        overridden_info = _make_info(processor, mm_processor_kwargs=override)
        assert overridden_info._get_video_do_resize() is expected


def test_video_processor_kwargs_and_video_do_resize_delegate_upstream():
    processor = _make_processor(video_processor=Qwen2VLVideoProcessor())
    processor.image_processor.do_resize = True
    processor.video_processor.do_resize = False
    info = _make_info(processor)

    supported = info.get_supported_mm_processor_kwargs()
    assert supported["videos_kwargs"] == set(processor.video_processor.valid_kwargs.__annotations__)
    assert info._get_video_do_resize() is False


def test_image_processing_info_keeps_image_only_processor_kwargs():
    processor = MingImageProcessor(image_processor=Qwen2VLImageProcessor(), tokenizer=_make_tokenizer())
    supported = _make_info(processor, info_cls=MingImageProcessingInfo).get_supported_mm_processor_kwargs()

    assert set(supported) == {"text_kwargs", "images_kwargs"}
    assert supported["images_kwargs"] == set(processor.image_processor.valid_kwargs.__annotations__)
