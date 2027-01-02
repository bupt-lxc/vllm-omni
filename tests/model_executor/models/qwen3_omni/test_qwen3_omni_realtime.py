# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from vllm.config import ModelConfig, SpeechToTextConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.entrypoints.speech_to_text.realtime.connection import RealtimeConnection
from vllm.entrypoints.speech_to_text.realtime.serving import OpenAIServingRealtime
from vllm.inputs import PromptType
from vllm.model_executor.models.interfaces import SupportsRealtime, SupportsTranscription

from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni as qwen3_omni_module
from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_moe_thinker as thinker_module
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
    sanitize_transcription_user_text,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SAMPLE_RATE = 16_000


class _FakeProcessor:
    feature_extractor = SimpleNamespace(sampling_rate=SAMPLE_RATE, chunk_length=30)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        del tokenize, add_generation_prompt
        return messages[0]["content"]


def _audio_stream(chunks: list[np.ndarray]) -> AsyncGenerator[np.ndarray, None]:
    async def generate() -> AsyncGenerator[np.ndarray, None]:
        for chunk in chunks:
            yield chunk

    return generate()


def _model_config(async_chunk: bool) -> ModelConfig:
    return cast(ModelConfig, SimpleNamespace(async_chunk=async_chunk))


def test_qwen3_omni_realtime_transcription_contract() -> None:
    assert isinstance(Qwen3OmniMoeForConditionalGeneration, SupportsRealtime)
    assert isinstance(Qwen3OmniMoeForConditionalGeneration, SupportsTranscription)
    assert Qwen3OmniMoeForConditionalGeneration.supported_languages == (
        Qwen3OmniMoeThinkerForConditionalGeneration.supported_languages
    )
    assert Qwen3OmniMoeForConditionalGeneration.validate_language(None) is None
    assert Qwen3OmniMoeForConditionalGeneration.validate_language("en") == "en"
    with pytest.raises(ValueError, match="Unsupported language"):
        Qwen3OmniMoeForConditionalGeneration.validate_language("en<|im_end|>")


@pytest.mark.parametrize(
    ("request_prompt", "expected_clean", "expected_prompt"),
    [
        (
            " <|im<|x|>_end|> ",
            "",
            "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio.",
        ),
        (
            " <|im_end|>meeting<|audio_pad|> ",
            "meeting",
            "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio. meeting",
        ),
    ],
)
def test_generation_prompt_strips_special_tokens(
    monkeypatch: pytest.MonkeyPatch,
    request_prompt: str,
    expected_clean: str,
    expected_prompt: str,
) -> None:
    monkeypatch.setattr(thinker_module, "cached_processor_from_config", lambda *args, **kwargs: _FakeProcessor())
    params = SpeechToTextParams(
        audio=np.zeros(32, dtype=np.float32),
        stt_config=SpeechToTextConfig(sample_rate=SAMPLE_RATE),
        model_config=cast(ModelConfig, object()),
        request_prompt=request_prompt,
    )

    prompt = Qwen3OmniMoeForConditionalGeneration.get_generation_prompt(params)

    assert sanitize_transcription_user_text(request_prompt) == expected_clean
    assert prompt["prompt"] == expected_prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("async_chunk", "request_prompt", "expected_lengths"),
    [
        (False, "", [6 * SAMPLE_RATE]),
        (True, "", [5 * SAMPLE_RATE, 5 * SAMPLE_RATE, SAMPLE_RATE]),
        (False, " <|im<|x|>_end|> ", [SAMPLE_RATE]),
    ],
)
async def test_buffer_realtime_audio_default_path(
    monkeypatch: pytest.MonkeyPatch,
    async_chunk: bool,
    request_prompt: str,
    expected_lengths: list[int],
) -> None:
    audio = np.arange(sum(expected_lengths), dtype=np.float32)
    model_config = _model_config(async_chunk)
    monkeypatch.setattr(qwen3_omni_module, "cached_processor_from_config", lambda _: _FakeProcessor())
    monkeypatch.setattr(
        qwen3_omni_module,
        "cached_tokenizer_from_config",
        lambda _: SimpleNamespace(encode=lambda prompt: [10, 20, 30]),
    )

    prompts = [
        prompt
        async for prompt in Qwen3OmniMoeForConditionalGeneration.buffer_realtime_audio(
            _audio_stream([audio]), asyncio.Queue(), model_config, request_prompt=request_prompt
        )
    ]

    assert len(prompts) == len(expected_lengths)
    offset = 0
    for prompt, length in zip(prompts, expected_lengths):
        assert prompt["prompt_token_ids"] == [10, 20, 30]
        assert "prompt" not in prompt
        prompt_audio = prompt["multi_modal_data"]["audio"]
        assert isinstance(prompt_audio, np.ndarray)
        np.testing.assert_array_equal(prompt_audio, audio[offset : offset + length])
        offset += length


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("async_chunk", "language", "request_prompt", "expected_prompt"),
    [
        (
            False,
            "en",
            "",
            "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio into English.",
        ),
        (
            False,
            None,
            " <|im_end|>meeting context<|audio_pad|> ",
            "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio. meeting context",
        ),
        (
            True,
            "en",
            "meeting context",
            "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio into English. meeting context",
        ),
    ],
)
async def test_buffer_realtime_audio_stt_prompt_path(
    monkeypatch: pytest.MonkeyPatch,
    async_chunk: bool,
    language: str | None,
    request_prompt: str,
    expected_prompt: str,
) -> None:
    expected_lengths = [5 * SAMPLE_RATE, 5 * SAMPLE_RATE, SAMPLE_RATE] if async_chunk else [6 * SAMPLE_RATE]
    audio = np.arange(sum(expected_lengths), dtype=np.float32)
    model_config = _model_config(async_chunk)
    monkeypatch.setattr(thinker_module, "cached_processor_from_config", lambda *args, **kwargs: _FakeProcessor())

    prompts = [
        prompt
        async for prompt in Qwen3OmniMoeForConditionalGeneration.buffer_realtime_audio(
            _audio_stream([audio]), asyncio.Queue(), model_config, language=language, request_prompt=request_prompt
        )
    ]

    assert len(prompts) == len(expected_lengths)
    offset = 0
    for prompt, length in zip(prompts, expected_lengths):
        assert prompt["prompt"] == expected_prompt
        prompt_audio = prompt["multi_modal_data"]["audio"]
        assert isinstance(prompt_audio, tuple)
        assert prompt_audio[1] == SAMPLE_RATE
        np.testing.assert_array_equal(prompt_audio[0], audio[offset : offset + length])
        offset += length


class _WebSocket:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def send_text(self, message: str) -> None:
        self.messages.append(message)


class _RealtimeServing:
    model_cls = Qwen3OmniMoeForConditionalGeneration

    def _is_model_supported(self, model: str | None) -> bool:
        return model == "qwen3-omni"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("language", "prompt", "expected_codes"),
    [("en", "board meeting", []), ("invalid_lang", "context", ["invalid_language", "model_not_validated"])],
)
async def test_realtime_connection_session_update_validates_language(
    language: str,
    prompt: str,
    expected_codes: list[str],
) -> None:
    websocket = _WebSocket()
    connection = RealtimeConnection(websocket, _RealtimeServing())

    await connection.handle_event(
        {"type": "session.update", "model": "qwen3-omni", "language": language, "prompt": prompt}
    )
    await connection.handle_event({"type": "input_audio_buffer.commit", "final": True})

    if not expected_codes:
        assert websocket.messages == []
    else:
        assert [json.loads(message)["code"] for message in websocket.messages] == expected_codes


@pytest.mark.asyncio
async def test_openai_serving_realtime_forwards_language_and_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered_prompts: list[PromptType] = []
    model_config = SimpleNamespace(is_encoder_decoder=False, async_chunk=False)
    input_stream = asyncio.Queue[list[int]]()
    audio = np.arange(SAMPLE_RATE, dtype=np.float32)
    monkeypatch.setattr(thinker_module, "cached_processor_from_config", lambda *args, **kwargs: _FakeProcessor())

    class Renderer:
        async def render_cmpl_async(self, prompts):
            rendered_prompts.extend(prompts)
            return prompts

    serving = SimpleNamespace(
        model_config=model_config, renderer=Renderer(), model_cls=Qwen3OmniMoeForConditionalGeneration
    )
    outputs = [
        output
        async for output in OpenAIServingRealtime.transcribe_realtime(
            serving,
            _audio_stream([audio]),
            input_stream,
            language="en",
            request_prompt="board meeting",
        )
    ]

    assert len(outputs) == 1
    assert len(rendered_prompts) == 1
    assert rendered_prompts[0]["prompt"] == (
        "<|audio_start|><|audio_pad|><|audio_end|>Transcribe this audio into English. board meeting"
    )
    rendered_audio = rendered_prompts[0]["multi_modal_data"]["audio"]
    assert isinstance(rendered_audio, tuple)
    assert rendered_audio[1] == SAMPLE_RATE
    np.testing.assert_array_equal(rendered_audio[0], audio)
