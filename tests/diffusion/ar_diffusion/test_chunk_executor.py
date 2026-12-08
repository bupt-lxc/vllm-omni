# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chunk execution preserves the scheduler's final-step interaction boundary."""

import multiprocessing as mp
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.worker.chunk_executor import advance_chunk
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState, StepWait
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ChunkStepper:
    """Advance callback that records the step it saw and moves the state on."""

    def __init__(self, state: StepRequestState, *, stuck: bool = False) -> None:
        self.state = state
        self.stuck = stuck
        self.calls: list[int] = []

    def __call__(self) -> BatchRunnerOutput:
        self.calls.append(self.state.step_in_chunk)
        if not self.stuck:
            self.state.step_in_chunk += 1
        return BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=self.state.step_in_chunk)])


class _NoAdvance:
    """Advance callback that fails the test if a chunk asks for more compute."""

    def __call__(self) -> BatchRunnerOutput:
        pytest.fail("A finished/cancelled request must not compute again")


def test_chunk_advances_to_penultimate_step_not_interaction_boundary():
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=4, step_in_chunk=1)
    states = {"a": state}
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=1)])
    advance = _ChunkStepper(state)

    result = advance_chunk("a", states, output, advance, previous_step=0)
    assert advance.calls == [1, 2]
    assert state.step_in_chunk == 3
    assert not result.get_request_output("a").finished


def test_chunk_stuck_model_is_bounded_and_drops_state():
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=2, step_in_chunk=0)
    states = {"a": state}
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=0)])
    advance = _ChunkStepper(state, stuck=True)

    result = advance_chunk("a", states, output, advance, previous_step=0)
    assert advance.calls == [0]
    assert "a" not in states
    member = result.get_request_output("a")
    assert member.finished
    assert member.result.error == "Chunk did not complete within 2 denoise steps"


def test_chunk_does_not_advance_after_output_or_cancellation():
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=2)
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=0, finished=True)])
    unexpected = _NoAdvance()

    assert advance_chunk("a", {"a": state}, output, unexpected, previous_step=0) is output
    output.get_request_output("a").finished = False
    assert advance_chunk("a", {}, output, unexpected, previous_step=0) is output


def test_chunk_budget_exhaustion_releases_request_through_callback():
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=2)
    states = {"a": state}
    released: list[str] = []
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=0)])
    advance = _ChunkStepper(state, stuck=True)

    def release(request_id: str) -> None:
        released.append(request_id)
        assert states.pop(request_id) is state

    result = advance_chunk("a", states, output, advance, previous_step=0, release_request=release)

    assert advance.calls == [0]
    assert released == ["a"]
    assert not states
    member = result.get_request_output("a")
    assert member is not None and member.finished
    assert member.result is not None and member.result.error == "Chunk did not complete within 2 denoise steps"


def test_chunk_normalizes_and_releases_a_local_empty_error():
    error = DiffusionOutput(error="", error_status_code=422, error_type="EmptyError")
    member = RunnerOutput(
        request_id="a",
        result=error,
        wait_for_interaction=StepWait(),
        streaming_media_duration=1.0,
        streaming_next_media_duration=2.0,
    )
    output = BatchRunnerOutput.from_list([member])
    released: list[str] = []

    result = advance_chunk("a", {}, output, _NoAdvance(), previous_step=0, release_request=released.append)

    assert released == ["a"]
    assert result.get_request_output("a") is member
    assert member.finished and member.result is error
    assert error.error == "Stepwise chunk execution failed"
    assert error.error_status_code == 422
    assert error.error_type == "EmptyError"
    assert member.wait_for_interaction is None
    assert member.streaming_media_duration == member.streaming_next_media_duration == 0.0


def test_chunk_release_failure_preserves_the_request_error():
    error = DiffusionOutput(error="invalid input", error_status_code=422, error_type="UnprocessableEntityError")
    member = RunnerOutput(request_id="a", result=error, wait_for_interaction=StepWait())
    output = BatchRunnerOutput.from_list([member])

    def release(request_id: str) -> None:
        assert request_id == "a"
        assert member.finished and member.wait_for_interaction is None
        raise RuntimeError("release hook failed")

    result = advance_chunk("a", {}, output, _NoAdvance(), previous_step=0, release_request=release)

    assert result.get_request_output("a") is member
    assert member.finished and member.result is error
    assert error.error == "invalid input; cleanup failed: release hook failed"
    assert error.error_status_code == 422
    assert error.error_type == "UnprocessableEntityError"


def _assert_chunk_step_consensus(
    rank: int,
    *,
    failed_rank: int | None = None,
    fail_on_advance: bool = False,
    diverged: bool = False,
    error_message: str = "invalid chunk input",
) -> None:
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=4, step_in_chunk=1)
    states = {"a": state}
    released: list[str] = []
    stepper = _ChunkStepper(state)
    error_type = "UnprocessableEntityError" if error_message else "EmptyError"
    local_error = (
        DiffusionOutput(error=error_message, error_status_code=422, error_type=error_type)
        if rank == failed_rank
        else None
    )
    first = RunnerOutput(request_id="a", step_index=1, result=None if fail_on_advance else local_error)
    if diverged:
        if rank == 1:
            states.clear()
        else:
            first.wait_for_interaction = StepWait()
            first.streaming_media_duration = 1.0
            first.streaming_next_media_duration = 2.0
    output = BatchRunnerOutput.from_list([] if diverged and rank == 1 else [first])

    def advance() -> BatchRunnerOutput:
        result = stepper()
        if fail_on_advance and local_error is not None:
            member = result.get_request_output("a")
            assert member is not None
            member.result = local_error
        return result

    def release(request_id: str) -> None:
        released.append(request_id)
        states.pop(request_id, None)

    output = advance_chunk("a", states, output, advance, previous_step=0, release_request=release)

    member = output.get_request_output("a")
    assert member is not None
    if failed_rank is None and not diverged:
        assert stepper.calls == [1, 2]
        assert not released
        assert states == {"a": state}
        assert state.step_in_chunk == member.step_index == 3
        assert not member.finished and member.result is None
        return

    assert stepper.calls == ([1] if fail_on_advance else [])
    assert not states
    assert released == ["a"]
    assert member.finished and member.result is not None
    if diverged:
        assert member.result.error == "Stepwise chunk execution diverged across ranks for request a"
        assert member.wait_for_interaction is None
        assert member.streaming_media_duration == member.streaming_next_media_duration == 0.0
    else:
        expected = f"Stepwise chunk execution failed on rank {failed_rank}"
        if rank == failed_rank:
            assert member.result is local_error
            expected = error_message or expected
        elif error_message:
            expected = f"{expected}: {error_message}"
        assert member.result.error == expected
        assert member.result.error_status_code == 422
        assert member.result.error_type == error_type


def _assert_chunk_budget_consensus(rank: int) -> None:
    state = StepRequestState("a", OmniDiffusionSamplingParams(), chunk_num_steps=2 if rank == 1 else 4)
    states = {"a": state}
    released: list[str] = []
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=0)])
    advance = _ChunkStepper(state, stuck=rank == 1)

    with patch.object(torch.distributed, "all_gather_object", wraps=torch.distributed.all_gather_object) as gather:

        def release(request_id: str) -> None:
            gather.assert_called_once()
            released.append(request_id)
            assert states.pop(request_id) is state

        result = advance_chunk("a", states, output, advance, previous_step=0, release_request=release)

    assert advance.calls == [0]
    assert not states
    assert released == ["a"]
    member = result.get_request_output("a")
    assert member is not None and member.finished and member.result is not None
    expected = "Chunk did not complete within 2 denoise steps"
    assert member.result.error == (f"Stepwise chunk execution failed on rank 1: {expected}" if rank == 0 else expected)


def _assert_chunk_position_validation(rank: int, *, invalid_plan: bool) -> None:
    state = StepRequestState(
        "a",
        OmniDiffusionSamplingParams(),
        chunk_index=-1 if invalid_plan and rank == 1 else 0,
        chunk_num_steps=4,
        step_in_chunk=1 if invalid_plan else rank + 1,
    )
    states = {"a": state}
    output = BatchRunnerOutput.from_list([RunnerOutput(request_id="a", step_index=state.step_in_chunk)])

    result = advance_chunk("a", states, output, _NoAdvance(), previous_step=0)

    assert not states
    member = result.get_request_output("a")
    assert member is not None and member.finished and member.result is not None
    if invalid_plan:
        expected = "A chunk plan requires a non-negative chunk and positive steps"
        if rank == 0:
            expected = f"Stepwise chunk execution failed on rank 1: {expected}"
    else:
        expected = "Stepwise chunk execution diverged across ranks for request a"
    assert member.result.error == expected


def _assert_chunk_stop_consensus(rank: int, *, rank_zero_finished: bool) -> None:
    state = StepRequestState(
        "a",
        OmniDiffusionSamplingParams(),
        chunk_index=0 if rank_zero_finished else rank,
        chunk_num_steps=4,
        step_in_chunk=3,
    )
    states = {"a": state}
    output = BatchRunnerOutput.from_list(
        [RunnerOutput(request_id="a", step_index=3, finished=rank_zero_finished and rank == 0)]
    )

    result = advance_chunk("a", states, output, _NoAdvance(), previous_step=2)

    assert not states
    member = result.get_request_output("a")
    assert member is not None and member.finished and member.result is not None
    assert member.result.error == "Stepwise chunk execution diverged across ranks for request a"


def _chunk_consensus_worker(rank: int, rendezvous: str) -> None:
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        world_group = parallel_state.init_world_group([0, 1], rank, "gloo")
        parallel_state._WORLD = world_group
        setattr(world_group, "device_group", object())
        _assert_chunk_step_consensus(rank, failed_rank=1)
        _assert_chunk_step_consensus(rank, failed_rank=0)
        _assert_chunk_step_consensus(rank, failed_rank=0, error_message="")
        _assert_chunk_step_consensus(rank, failed_rank=1, fail_on_advance=True)
        _assert_chunk_step_consensus(rank, diverged=True)
        _assert_chunk_step_consensus(rank)
        _assert_chunk_budget_consensus(rank)
        _assert_chunk_position_validation(rank, invalid_plan=False)
        _assert_chunk_position_validation(rank, invalid_plan=True)
        _assert_chunk_stop_consensus(rank, rank_zero_finished=False)
        _assert_chunk_stop_consensus(rank, rank_zero_finished=True)
    finally:
        parallel_state._WORLD = None
        torch.distributed.destroy_process_group()


def test_chunk_step_consensus_across_gloo_ranks(tmp_path: Path):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("Test requires Gloo")

    ctx = mp.get_context("spawn")
    workers = []
    try:
        for rank in range(2):
            worker = ctx.Process(target=_chunk_consensus_worker, args=(rank, str(tmp_path / "rendezvous")))
            worker.start()
            workers.append(worker)
        for rank, worker in enumerate(workers):
            worker.join(timeout=60)
            assert worker.exitcode == 0, f"Chunk consensus worker {rank} exit code: {worker.exitcode}"
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=5)
