# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chunk-step execution policy below the request/session runner."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.distributed.member_batch import ChunkStepPlan, planned_task
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput, StepRequestState

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator

logger = init_logger(__name__)
_STEP_KEY_SENTINEL = 1 << 62


def _chunk_step_pending(
    request_id: str,
    states: MutableMapping[str, StepRequestState],
    output: BatchRunnerOutput,
) -> bool:
    """More steps of this request's current chunk remain after ``output``."""
    member = output.get_request_output(request_id)
    return member is not None and not member.finished and member.result is None and request_id in states


def get_chunk_consensus_world_group() -> GroupCoordinator | None:
    """Return the diffusion world group for host control-plane voting, or ``None`` for single-rank runs."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() <= 1:
        return None

    from vllm_omni.diffusion.distributed.parallel_state import get_world_group

    try:
        world_group = get_world_group()
    except AssertionError:
        return None
    if world_group.world_size <= 1 or world_group.cpu_group is None:
        return None
    return world_group


def sync_chunk_step_decision(
    world_group: GroupCoordinator | None,
    *,
    local_proceed: bool,
    local_failed: bool,
    step_key: tuple[int, int] | None = None,
) -> tuple[bool, bool, bool]:
    """Agree across all world ranks on whether to proceed, stop, or fail a grouped chunk step.

    Votes over ``world_group.cpu_group`` so host control state does not allocate
    device tensors or synchronize queued device work on each grouped step. When
    ``step_key`` is provided on every rank, proceeding ranks also verify that
    they agree on ``(chunk_index, step_in_chunk)`` in the same reduction.
    """
    if world_group is None:
        return local_proceed, not local_proceed, local_failed

    votes = [int(local_proceed), int(not local_proceed), int(local_failed)]
    dtype = torch.int32
    if step_key is not None:
        dtype = torch.int64
        if local_proceed:
            chunk, step = step_key
            votes.extend((chunk, -chunk, step, -step))
        else:
            votes.extend((-_STEP_KEY_SENTINEL,) * 4)
    flags = torch.tensor(votes, dtype=dtype, device="cpu")
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX, group=world_group.cpu_group)
    any_proceed, any_stop, any_failed = (bool(flags[i].item()) for i in range(3))
    if step_key is not None and any_proceed and not any_stop and not any_failed:
        any_stop = flags[3].item() != -flags[4].item() or flags[5].item() != -flags[6].item()
    return any_proceed, any_stop, any_failed


def _gather_peer_error(
    world_group: GroupCoordinator,
    *,
    local_failed: bool,
    member: RunnerOutput | None,
) -> DiffusionOutput:
    """Collect the failing rank's error and client-error metadata onto every rank."""
    local_payload = None
    if local_failed and member is not None and member.result is not None:
        local_payload = (
            world_group.rank_in_group,
            member.result.error,
            member.result.error_status_code,
            member.result.error_type,
        )

    gathered: list[tuple[int, str | None, int | None, str | None] | None] = [None] * world_group.world_size
    torch.distributed.all_gather_object(gathered, local_payload, group=world_group.cpu_group)
    for payload in gathered:
        if payload is not None:
            failed_rank, err_msg, err_status_code, err_type = payload
            error = f"Stepwise chunk execution failed on rank {failed_rank}"
            if err_msg:
                error = f"{error}: {err_msg}"
            return DiffusionOutput(error=error, error_status_code=err_status_code, error_type=err_type)
    return DiffusionOutput(error="Stepwise chunk execution failed on another rank")


def _fail_request_output(
    output: BatchRunnerOutput, request_id: str, error_output: DiffusionOutput
) -> BatchRunnerOutput:
    """Mark ``request_id`` as finished with ``error_output`` and clear partial chunk-boundary metadata."""
    if (member := output.get_request_output(request_id)) is not None:
        member.finished = True
        member.result = error_output
        member.wait_for_interaction = None
        member.streaming_media_duration = 0.0
        member.streaming_next_media_duration = 0.0
        return output
    return BatchRunnerOutput.from_list(
        [
            *output.runner_outputs,
            RunnerOutput(request_id=request_id, step_index=None, finished=True, result=error_output),
        ]
    )


def advance_chunk(
    request_id: str,
    states: MutableMapping[str, StepRequestState],
    output: BatchRunnerOutput,
    advance: Callable[[], BatchRunnerOutput],
    *,
    previous_step: int | None,
    release_request: Callable[[str], None] | None = None,
) -> BatchRunnerOutput:
    """Advance through the penultimate step, preserving the interaction boundary.

    The scheduler gets a fresh cycle before the final denoise step can decode
    and apply interactions. A model may finish early, fail, or drop its state;
    none of those cases may trigger another compute. The initial step has
    already executed and counts against the chunk's bounded compute budget.

    In multi-rank execution, every world rank votes on the CPU process group
    before each continuation step so a rank-local failure, budget exhaustion,
    or step divergence stops every rank before the next denoise collective,
    retires the request via ``release_request``, and propagates the error.
    """

    def _release(req_id: str) -> None:
        if release_request is not None:
            release_request(req_id)
        else:
            states.pop(req_id, None)

    world_group = get_chunk_consensus_world_group()
    plan: ChunkStepPlan | None = None
    calls = 1
    while True:
        member = output.get_request_output(request_id)
        local_failed = member is not None and member.result is not None and member.result.error is not None
        local_continue = False
        step_key = (0, 0)
        next_previous_step = previous_step
        if _chunk_step_pending(request_id, states, output):
            state = states[request_id]
            if plan is None and state.chunk_num_steps is not None:
                try:
                    plan = ChunkStepPlan(state.chunk_index, state.chunk_num_steps)
                except ValueError as exc:
                    local_failed = True
                    output = _fail_request_output(output, request_id, DiffusionOutput.from_exception(exc))
                    member = output.get_request_output(request_id)
            if plan is not None:
                final = planned_task(plan, plan.num_slots - 1, 0)
                assert final is not None
                reached_penultimate = (
                    state.step_in_chunk > 0 and state.step_in_chunk == final[1] and state.step_in_chunk != previous_step
                )
                if not reached_penultimate:
                    if calls >= plan.num_slots:
                        local_failed = True
                        output = _fail_request_output(
                            output,
                            request_id,
                            DiffusionOutput(error=f"Chunk did not complete within {plan.num_slots} denoise steps"),
                        )
                        member = output.get_request_output(request_id)
                    else:
                        local_continue = True
                        next_previous_step = state.step_in_chunk
                        step_key = (state.chunk_index, state.step_in_chunk)

        any_continue, any_stop, any_failed = sync_chunk_step_decision(
            world_group, local_proceed=local_continue, local_failed=local_failed, step_key=step_key
        )
        if any_continue and not any_stop and not any_failed:
            previous_step = next_previous_step
            calls += 1
            output = advance()
            continue
        if any_failed:
            peer_error = None
            if world_group is not None:
                peer_error = _gather_peer_error(world_group, local_failed=local_failed, member=member)
            if local_failed:
                assert member is not None and member.result is not None
                error_output = member.result
                if not error_output.error:
                    error_output.error = "Stepwise chunk execution failed"
                    if world_group is not None:
                        error_output.error = f"Stepwise chunk execution failed on rank {world_group.rank_in_group}"
            else:
                assert peer_error is not None
                error_output = peer_error
        elif any_continue and any_stop:
            error_output = DiffusionOutput(
                error=f"Stepwise chunk execution diverged across ranks for request {request_id}"
            )
        else:
            break

        output = _fail_request_output(output, request_id, error_output)
        try:
            _release(request_id)
        except Exception as cleanup_exc:
            logger.error(
                "Failed to release stepwise request %s after chunk failure: %s", request_id, cleanup_exc, exc_info=True
            )
            error_output.error = f"{error_output.error}; cleanup failed: {cleanup_exc}"
        break
    return output
