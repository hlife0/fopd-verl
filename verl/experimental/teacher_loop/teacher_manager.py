# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import asyncio
import json
import logging
import os
import time
from typing import Any, Optional
from uuid import uuid4

import torch
from omegaconf import DictConfig
from torch.nn import functional as F

from verl.experimental.teacher_loop.teacher_dynamic_budget import (
    DynamicTeacherPacer,
    get_dyn_budget_config_from_env,
)
from verl.experimental.teacher_loop.teacher_follow import (
    FOLLOW_KV_BLOCK_SIZE,
    FollowMidGate,
    StudentTokenState,
    TeacherFollowAccumulator,
    TeacherFollowGapError,
    _should_submit_follow,
    _valid_teacher_rows,
    copy_teacher_engine_timings,
    follow_request_priority,
    follow_submit_len,
    unpack_teacher_extract,
)
from verl.experimental.teacher_loop.teacher_rectangle import follow_submit_len_rect, get_rect_config_from_env
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import (
    DistillationConfig,
    DistillationLossConfig,
    DistillationTeacherModelConfig,
)
from verl.workers.rollout.llm_server import LLMServerClient

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# Re-export follow types so existing imports from this module keep working.
__all__ = [
    "AsyncTeacherLLMServerManager",
    "StudentTokenState",
    "TeacherFollowAccumulator",
    "TeacherFollowGapError",
    "_get_teacher_sampling_params",
    "_should_submit_follow",
    "_valid_teacher_rows",
]


async def _wait_for_follow_progress(state: StudentTokenState, scored_seq_len: int) -> None:
    """Recheck follow eligibility after clearing stale notifications, then wait if needed."""
    state.event.clear()
    if follow_submit_len(len(state.snapshot()), state.student_done, scored_seq_len) > scored_seq_len:
        return
    if state.student_done:
        return
    await state.event.wait()


async def _wait_for_follow_progress_rect(state: StudentTokenState, scored_seq_len: int, rect_t: int) -> None:
    """Recheck rectangle-follow eligibility after clearing stale notifications, then wait if needed."""
    state.event.clear()
    if follow_submit_len_rect(len(state.snapshot()), state.student_done, scored_seq_len, rect_t) > scored_seq_len:
        return
    if state.student_done:
        return
    await state.event.wait()


def _dump_follow_request_log(request_id: str, request_log: list[dict[str, Any]]) -> None:
    out_dir = os.environ.get("FOPD_SAMPLE_TRACE_DIR")
    if not out_dir or not request_log:
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "teacher_requests.jsonl")
    with open(path, "a", encoding="utf-8") as fh:
        for index, row in enumerate(request_log):
            fh.write(json.dumps({"request_id": request_id, "request_index": index, **row}) + "\n")


def _teacher_topk_width(distillation_loss_config: DistillationLossConfig) -> int:
    num_logprobs = distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0
    return max(int(num_logprobs or 0), 1)


def _teacher_num_logprobs(distillation_loss_config: DistillationLossConfig) -> int:
    return distillation_loss_config.topk if distillation_loss_config.loss_settings.use_topk else 0


def _get_teacher_sampling_params(
    teacher_model_config: DistillationTeacherModelConfig,
    distillation_loss_config: DistillationLossConfig,
    follow: bool = False,
    need_decode_topk: bool = False,
) -> dict[str, Any]:
    """Get sampling parameters for teacher model when computing log probabilities for distillation."""
    # Temperature has no effect on prompt_logprobs: the teacher performs a forward pass over
    # existing tokens (no sampling). Always use temperature=1.0 regardless of the config value.
    # The default distillation.yaml copies the student rollout temperature via Hydra interpolation
    # (temperature: ${oc.select:actor_rollout_ref.rollout.temperature}), which causes a spurious
    # crash when rollout.temperature != 1.0.
    if teacher_model_config.inference.temperature != 1.0:
        logger.warning(
            "Teacher inference temperature is set to %.1f, but temperature has no effect "
            "on prompt_logprobs (forward pass only). Using temperature=1.0.",
            teacher_model_config.inference.temperature,
        )
    num_logprobs = _teacher_num_logprobs(distillation_loss_config)
    params: dict[str, Any] = {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": num_logprobs,
        "detokenize": False,
    }
    if follow:
        # vLLM 0.24 defaults skip_reading_prefix_cache=True whenever prompt_logprobs
        # is set, which recomputes the whole prefix. Follow must read the cache.
        params["skip_reading_prefix_cache"] = False
    if follow or need_decode_topk:
        # max_tokens=1 decode row fills the dummy last position of this request
        # so the next cache-hit request does not leave a one-token hole.
        # Needed even when prompt_logprobs=0 (loss_mode without top-k).
        params["logprobs"] = max(int(num_logprobs or 0), 1)
    return params


def _pad_teacher_outputs(
    teacher_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    prompt_width: int,
    response_width: int,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO(wuxibin): remove padding and use tensordict.
    left_pad_size = prompt_width - prompt_length
    right_pad_size = response_width - response_length
    padding = (0, 0, left_pad_size, right_pad_size)
    return (
        F.pad(teacher_ids, padding, value=pad_token_id).unsqueeze(0),
        F.pad(teacher_logprobs, padding, value=0.0).unsqueeze(0),
    )


def _make_follow_mid_gate(distillation_config: DistillationConfig, config: DictConfig) -> Optional[FollowMidGate]:
    """Split the global mid-follow caps evenly over the AgentLoop workers."""
    max_requests = int(distillation_config.teacher_follow_mid_max_requests or 0)
    max_tokens = int(distillation_config.teacher_follow_mid_max_tokens or 0)
    if not distillation_config.teacher_follow or not (max_requests or max_tokens):
        return None
    workers = max(int(config.actor_rollout_ref.rollout.agent.num_workers), 1)
    return FollowMidGate(
        max_requests=-(-max_requests // workers),
        max_tokens=-(-max_tokens // workers),
    )


class AsyncTeacherLLMServerManager:
    """Teacher-specific async client used for distillation logprob computation."""

    def __init__(
        self,
        config: DictConfig,
        teacher_client: dict[str, LLMServerClient],
        rect_coordinator: Any = None,
        dyn_budget_config: Optional[dict[str, Any]] = None,
    ):
        self.distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)
        self.distillation_loss_config: DistillationLossConfig = self.distillation_config.distillation_loss
        self.teacher_key: str = self.distillation_config.teacher_key

        self.teacher_model_configs: dict[str, DistillationTeacherModelConfig] = self.distillation_config.teacher_models
        expected = set(self.teacher_model_configs)
        if set(teacher_client.keys()) != expected:
            raise ValueError(
                f"teacher client keys {sorted(teacher_client.keys())} "
                f"do not match teacher routing keys {sorted(expected)}."
            )
        self.teacher_client: dict[str, LLMServerClient] = teacher_client
        self.follow_mid_gate = _make_follow_mid_gate(self.distillation_config, config)
        self.rect_coordinator = rect_coordinator
        if dyn_budget_config is None and self.distillation_config.teacher_follow:
            dyn_budget_config = get_dyn_budget_config_from_env()
        self.dyn_pacer = DynamicTeacherPacer(**dyn_budget_config) if dyn_budget_config is not None else None

    def _resolve_teacher_key(self, routing_key: Optional[str]) -> str:
        if len(self.teacher_model_configs) == 1:
            # Single-teacher path: route everything to the one teacher regardless of the sample's key.
            return next(iter(self.teacher_model_configs))
        if routing_key is None:
            raise ValueError(
                f"Routing key is required for multi-teacher distillation "
                f"(configured via distillation.teacher_key={self.teacher_key!r})."
            )
        if routing_key not in self.teacher_model_configs:
            raise ValueError(
                f"No teacher configured for routing key {routing_key!r}. "
                f"Configured teachers: {sorted(self.teacher_model_configs)}."
            )
        return routing_key

    async def _teacher_forward(
        self,
        sequence_ids: list[int],
        *,
        request_id: str,
        follow: bool,
        need_decode_topk: bool = False,
        skip_prefix_cache: bool = False,
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        routing_key: Optional[str] = None,
        priority: int = 0,
    ) -> dict:
        multi_modal_data = multi_modal_data or {}
        teacher_key = self._resolve_teacher_key(routing_key)
        teacher_model_config = self.teacher_model_configs[teacher_key]
        client = self.teacher_client[teacher_key]
        sampling_params = _get_teacher_sampling_params(
            teacher_model_config,
            self.distillation_loss_config,
            follow=follow,
            need_decode_topk=need_decode_topk,
        )
        if skip_prefix_cache:
            sampling_params["skip_reading_prefix_cache"] = True
        teacher_output = await client.generate(
            request_id=request_id,
            prompt_ids=sequence_ids,
            sampling_params=dict(sampling_params),
            image_data=multi_modal_data.get("images"),
            video_data=multi_modal_data.get("videos"),
            audio_data=multi_modal_data.get("audios"),
            mm_processor_kwargs=mm_processor_kwargs,
            priority=priority,
        )
        extra = teacher_output.extra_fields
        if not follow:
            teacher_ids = torch.tensor(extra["prompt_ids"], dtype=torch.int32)
            teacher_logprobs = torch.tensor(extra["prompt_logprobs"])
            assert teacher_ids.shape[0] == teacher_logprobs.shape[0] == len(sequence_ids)
        return extra

    async def compute_teacher_logprobs_single(
        self,
        sequence_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        routing_key: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Compute teacher log probabilities for a single unpadded sequence."""
        extra = await self._teacher_forward(
            sequence_ids,
            request_id=uuid4().hex,
            follow=False,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
            routing_key=routing_key,
        )
        return (
            torch.tensor(extra["prompt_ids"], dtype=torch.int32),
            torch.tensor(extra["prompt_logprobs"]),
            extra,
        )

    async def _fill_unscored_prefix(
        self,
        acc: TeacherFollowAccumulator,
        seq: list[int],
        compute_start: int,
        request_id: str,
        routing_key: Optional[str],
        state: StudentTokenState,
        priority: int = 0,
    ) -> None:
        """Recompute only the jumped prefix (shared-prompt / block-aligned cache).

        The hole request runs one token past the hole so its own dummy last row
        lands where the retried extract starts and is overwritten by a real row.
        """
        hole_end = min(max(compute_start, acc.filled_real + 1), len(seq))
        hole_seq = seq[: min(hole_end + 1, len(seq))]
        hole_extra = await self._teacher_forward(
            hole_seq,
            request_id=request_id,
            follow=False,
            need_decode_topk=True,
            multi_modal_data=state.multi_modal_data,
            mm_processor_kwargs=state.mm_processor_kwargs,
            routing_key=routing_key,
            priority=priority,
        )
        hole_ids, hole_lps, hole_dec_ids, hole_dec_lps, _ = unpack_teacher_extract(hole_extra)
        acc.apply(
            seq_len=len(hole_seq),
            num_cached=0,
            extracted_ids=hole_ids,
            extracted_lps=hole_lps,
            decode_ids=hole_dec_ids,
            decode_lps=hole_dec_lps,
        )

    async def _apply_follow_extract(
        self,
        acc: TeacherFollowAccumulator,
        seq: list[int],
        extra: dict[str, Any],
        request_id: str,
        routing_key: Optional[str],
        state: StudentTokenState,
        priority: int = 0,
    ) -> int:
        """Apply a follow extract. Returns 1 if a hole-fill request was issued."""
        extracted_ids, extracted_lps, decode_ids, decode_lps, num_cached = unpack_teacher_extract(extra)
        try:
            acc.apply(
                seq_len=len(seq),
                num_cached=num_cached,
                extracted_ids=extracted_ids,
                extracted_lps=extracted_lps,
                decode_ids=decode_ids,
                decode_lps=decode_lps,
            )
            return 0
        except TeacherFollowGapError as exc:
            await self._fill_unscored_prefix(acc, seq, exc.compute_start, request_id, routing_key, state, priority)
        try:
            acc.apply(
                seq_len=len(seq),
                num_cached=num_cached,
                extracted_ids=extracted_ids,
                extracted_lps=extracted_lps,
                decode_ids=decode_ids,
                decode_lps=decode_lps,
            )
        except TeacherFollowGapError:
            # Prefix is scored; the next loop iteration submits the remaining suffix.
            logger.warning(
                "Teacher follow hole fill left a suffix gap: filled_real=%s seq_len=%s num_cached=%s",
                acc.filled_real,
                len(seq),
                num_cached,
            )
        return 1

    async def _follow_forward(
        self,
        payload: list[int],
        request_id: str,
        routing_key: Optional[str],
        state: StudentTokenState,
        priority: int,
        skip_prefix_cache: bool = False,
    ) -> dict:
        """Submit one follow request."""
        return await self._teacher_forward(
            payload,
            request_id=request_id,
            follow=True,
            skip_prefix_cache=skip_prefix_cache,
            multi_modal_data=state.multi_modal_data,
            mm_processor_kwargs=state.mm_processor_kwargs,
            routing_key=routing_key,
            priority=priority,
        )

    async def compute_teacher_logprobs_follow(
        self,
        state: StudentTokenState,
        request_id: str,
        routing_key: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Follow one Student sequence: at most one in-flight Teacher request
        (two while a final request overtakes a mid hop).

        Idle signal is this sequence's previous Teacher request finishing.
        Mid-follow payload is the current prefix cut to whole KV blocks plus one
        token; the last request after Student finishes is the full prefix. Compute
        is the suffix.
        """
        await state.ready.wait()
        acc = TeacherFollowAccumulator(_teacher_topk_width(self.distillation_loss_config))
        extra_out: dict[str, Any] = {}
        teacher_start_ts = None
        num_requests = 0
        first_prefill_s = None
        last_cached = None
        last_prefill_s = None
        request_log: list[dict[str, Any]] = []
        validation_prefixes = [] if os.environ.get("FOPD_FOLLOW_VALIDATE") == "1" else None

        prioritize_done = self.distillation_config.teacher_follow_priority
        overtake = self.distillation_config.teacher_follow_final_overtakes_mid
        gate = self.follow_mid_gate
        gate_wait_since = None

        def _record(
            seq_len,
            payload_len,
            scored_before,
            extra,
            submit_ts,
            priority,
            gate_wait_s,
            extra_calls,
            rect_batch_id=None,
        ):
            nonlocal num_requests, last_cached, last_prefill_s, first_prefill_s, extra_out
            # extra is None for a mid hop dropped because the final request overtook it.
            num_requests += 1 + extra_calls
            row = {
                "seq_len": int(seq_len),
                "payload_len": int(payload_len),
                "new_tokens": int(payload_len - scored_before),
                "scored_before": int(scored_before),
                "num_cached": None if extra is None else int(extra.get("num_cached_tokens") or 0),
                "prefill_s": None if extra is None else extra.get("engine_prefill_s"),
                "submit_ts": submit_ts,
                "done_ts": time.time(),
                "prompt_len": len(state.prompt_ids),
                "student_done": bool(state.student_done),
                "priority": int(priority),
                "gate_wait_s": gate_wait_s,
                "overtaken": extra is None,
                "hole_fills": int(extra_calls),
            }
            if rect_batch_id is not None:
                row["rect_batch_id"] = int(rect_batch_id)
            request_log.append(row)
            _follow_cache_log = os.environ.get("FOPD_FOLLOW_CACHE_LOG")
            if _follow_cache_log:
                with open(_follow_cache_log, "a", encoding="utf-8") as _fh:
                    _fh.write(json.dumps({"request_id": request_id, "n": num_requests, **row}) + "\n")
            if extra is None:
                return
            last_cached = row["num_cached"]
            last_prefill_s = row["prefill_s"]
            if first_prefill_s is None:
                first_prefill_s = last_prefill_s
            extra_out = extra
            copy_teacher_engine_timings(extra_out, extra)

        rect_coordinator = getattr(self, "rect_coordinator", None)
        if rect_coordinator is not None:
            rect_cfg = get_rect_config_from_env()
            rect_t = rect_cfg["rect_t"] if rect_cfg is not None else 0
            dynamic_rect = bool(rect_cfg and rect_cfg.get("dynamic_spec"))
            await rect_coordinator.register_sequence.remote(request_id)
            try:
                while True:
                    seq = state.snapshot()
                    student_done = state.student_done
                    avail_len = follow_submit_len_rect(len(seq), student_done, acc.scored_seq_len, rect_t)
                    if avail_len > acc.scored_seq_len:
                        wait_start = time.time()
                        batch_id = None
                        stop_updates = asyncio.Event()

                        async def _push_updates(
                            initial_len: int, initial_done: bool, stop: asyncio.Event = stop_updates
                        ) -> None:
                            last_len = initial_len
                            last_done = initial_done
                            while not stop.is_set():
                                state.event.clear()
                                cur_len = len(state.snapshot())
                                cur_done = state.student_done
                                if (cur_done and not last_done) or (cur_len - last_len >= FOLLOW_KV_BLOCK_SIZE):
                                    last_len = cur_len
                                    last_done = cur_done
                                    await rect_coordinator.update_candidate.remote(
                                        request_id, acc.scored_seq_len, cur_len, cur_done
                                    )
                                    if cur_done:
                                        return
                                wait_state = asyncio.create_task(state.event.wait())
                                wait_stop = asyncio.create_task(stop.wait())
                                try:
                                    await asyncio.wait({wait_state, wait_stop}, return_when=asyncio.FIRST_COMPLETED)
                                finally:
                                    for t in (wait_state, wait_stop):
                                        if not t.done():
                                            t.cancel()
                                    await asyncio.gather(wait_state, wait_stop, return_exceptions=True)

                        updater = asyncio.create_task(_push_updates(len(seq), student_done))
                        try:
                            batch_id, granted_len = await rect_coordinator.acquire_slot.remote(
                                request_id, acc.scored_seq_len, len(seq), student_done
                            )
                        except BaseException:
                            stop_updates.set()
                            updater.cancel()
                            await asyncio.gather(updater, return_exceptions=True)
                            try:
                                await rect_coordinator.cancel_or_release.remote(request_id, None)
                            except Exception:
                                pass
                            raise
                        stop_updates.set()
                        updater.cancel()
                        await asyncio.gather(updater, return_exceptions=True)

                        try:
                            fresh_seq = state.snapshot()
                            fresh_done = state.student_done
                            submit_len = follow_submit_len_rect(len(fresh_seq), fresh_done, acc.scored_seq_len, rect_t)
                            if dynamic_rect:
                                # The coordinator's current T is authoritative.
                                # Static mode retains its existing fresh-snapshot behavior.
                                submit_len = min(len(fresh_seq), granted_len)
                                if fresh_done and os.environ.get("FOPD_RECT_FINAL_UNCAPPED") == "1":
                                    submit_len = len(fresh_seq)
                            if submit_len <= acc.scored_seq_len:
                                submit_len = avail_len
                                fresh_seq = seq
                                fresh_done = student_done
                            priority = follow_request_priority(fresh_done, prioritize_done)
                            if teacher_start_ts is None:
                                teacher_start_ts = time.time()
                            scored_before = acc.scored_seq_len
                            submit_ts = time.time()
                            gate_wait_s = submit_ts - wait_start
                            payload = fresh_seq[:submit_len]
                            if validation_prefixes is not None:
                                validation_prefixes.append(list(payload))
                            hop = asyncio.ensure_future(
                                self._follow_forward(
                                    payload,
                                    request_id,
                                    routing_key,
                                    state,
                                    priority,
                                    skip_prefix_cache=acc.scored_seq_len == 0,
                                )
                            )
                            done_wait = None
                            final_seq = None
                            try:
                                if (overtake or dynamic_rect) and not fresh_done:
                                    done_wait = asyncio.ensure_future(state.done.wait())
                                    await asyncio.wait({hop, done_wait}, return_when=asyncio.FIRST_COMPLETED)
                                if dynamic_rect and state.student_done:
                                    # Notify even if this hop has already scored the final
                                    # prefix or overtaking is off: drain must not await a reply.
                                    await rect_coordinator.update_candidate.remote(
                                        request_id, acc.scored_seq_len, len(state.snapshot()), True
                                    )
                                if not hop.done() and state.student_done and overtake:
                                    final_snapshot = state.snapshot()
                                    final_len = follow_submit_len_rect(
                                        len(final_snapshot), True, acc.scored_seq_len, rect_t
                                    )
                                    if final_len > len(payload):
                                        # Reuse this sequence's slot while the bounded final slice
                                        # overtakes its mid hop. Acquiring a second window slot can
                                        # deadlock when all W batches are waiting for final replies.
                                        await rect_coordinator.update_candidate.remote(
                                            request_id, acc.scored_seq_len, len(final_snapshot), True
                                        )
                                        final_seq = final_snapshot[:final_len]
                                        final_priority = follow_request_priority(True, prioritize_done)
                                        final_submit_ts = time.time()
                                        final_extra = await self._follow_forward(
                                            final_seq,
                                            request_id,
                                            routing_key,
                                            state,
                                            final_priority,
                                            skip_prefix_cache=acc.scored_seq_len == 0,
                                        )
                                        if int(final_extra.get("num_cached_tokens") or 0) <= acc.scored_seq_len:
                                            hop.cancel()
                                            await asyncio.gather(hop, return_exceptions=True)
                                extra = None if hop.cancelled() else await hop
                            finally:
                                pending = [t for t in (hop, done_wait) if t is not None and not t.done()]
                                for task in pending:
                                    task.cancel()
                                if pending:
                                    await asyncio.gather(*pending, return_exceptions=True)
                        finally:
                            await rect_coordinator.cancel_or_release.remote(request_id, batch_id)

                        extra_calls = 0
                        if extra is not None:
                            extra_calls = await self._apply_follow_extract(
                                acc, payload, extra, request_id, routing_key, state, priority
                            )
                        _record(
                            len(fresh_seq),
                            submit_len,
                            scored_before,
                            extra,
                            submit_ts,
                            priority,
                            gate_wait_s,
                            extra_calls,
                            rect_batch_id=batch_id,
                        )
                        if final_seq is not None:
                            scored_before = acc.scored_seq_len
                            extra_calls = await self._apply_follow_extract(
                                acc, final_seq, final_extra, request_id, routing_key, state, final_priority
                            )
                            _record(
                                len(final_snapshot),
                                len(final_seq),
                                scored_before,
                                final_extra,
                                final_submit_ts,
                                final_priority,
                                0.0,
                                extra_calls,
                                rect_batch_id=batch_id,
                            )
                    elif state.student_done:
                        break
                    else:
                        await _wait_for_follow_progress_rect(state, acc.scored_seq_len, rect_t)
            finally:
                try:
                    await rect_coordinator.unregister_sequence.remote(request_id)
                except Exception:
                    pass
        dyn_pacer: Optional[DynamicTeacherPacer] = getattr(self, "dyn_pacer", None)
        if dyn_pacer is not None:
            dyn_pacer.register_sequence(request_id, state)
            try:
                while True:
                    wait_start = time.time()
                    submit_len, is_done_disp = await dyn_pacer.wait_and_admit(request_id, state, acc.scored_seq_len)
                    seq = state.snapshot()
                    student_done = state.student_done
                    if student_done:
                        submit_len = follow_submit_len(len(seq), True, acc.scored_seq_len)
                        if not is_done_disp and submit_len > acc.scored_seq_len:
                            dyn_pacer.record_done_dispatch(submit_len - acc.scored_seq_len)
                    if submit_len > acc.scored_seq_len:
                        priority = follow_request_priority(student_done, prioritize_done)
                        if teacher_start_ts is None:
                            teacher_start_ts = time.time()
                        scored_before = acc.scored_seq_len
                        submit_ts = time.time()
                        gate_wait_s = max(0.0, submit_ts - wait_start)
                        payload = seq[:submit_len]
                        if validation_prefixes is not None:
                            validation_prefixes.append(list(payload))
                        is_mid = not student_done
                        if is_mid:
                            dyn_pacer.set_in_flight_mid(request_id, True, submit_len - scored_before)
                        hop = asyncio.ensure_future(
                            self._follow_forward(
                                payload,
                                request_id,
                                routing_key,
                                state,
                                priority,
                                skip_prefix_cache=acc.scored_seq_len == 0,
                            )
                        )
                        if is_mid:
                            hop.add_done_callback(
                                lambda _task, rid=request_id: dyn_pacer.set_in_flight_mid(rid, False, 0)
                            )
                        final_seq = None
                        done_wait = None
                        try:
                            if overtake and not student_done:
                                done_wait = asyncio.ensure_future(state.done.wait())
                                await asyncio.wait({hop, done_wait}, return_when=asyncio.FIRST_COMPLETED)
                            if not hop.done() and state.student_done and overtake:
                                final_seq = state.snapshot()
                                if len(final_seq) > len(payload):
                                    dyn_pacer.record_done_dispatch(len(final_seq) - acc.scored_seq_len)
                                    final_priority = follow_request_priority(True, prioritize_done)
                                    final_submit_ts = time.time()
                                    final_extra = await self._follow_forward(
                                        final_seq,
                                        request_id,
                                        routing_key,
                                        state,
                                        final_priority,
                                        skip_prefix_cache=acc.scored_seq_len == 0,
                                    )
                                    if int(final_extra.get("num_cached_tokens") or 0) <= acc.scored_seq_len:
                                        hop.cancel()
                                        await asyncio.gather(hop, return_exceptions=True)
                                else:
                                    final_seq = None
                            extra = None if hop.cancelled() else await hop
                        finally:
                            pending_tasks = [task for task in (hop, done_wait) if task is not None and not task.done()]
                            for task in pending_tasks:
                                task.cancel()
                            if pending_tasks:
                                await asyncio.gather(*pending_tasks, return_exceptions=True)
                        extra_calls = 0
                        if extra is not None:
                            extra_calls = await self._apply_follow_extract(
                                acc, payload, extra, request_id, routing_key, state, priority
                            )
                            dyn_pacer.update_scored_len(request_id, acc.scored_seq_len)
                        _record(
                            len(seq), submit_len, scored_before, extra, submit_ts, priority, gate_wait_s, extra_calls
                        )
                        if final_seq is not None:
                            scored_before = acc.scored_seq_len
                            extra_calls = await self._apply_follow_extract(
                                acc, final_seq, final_extra, request_id, routing_key, state, final_priority
                            )
                            dyn_pacer.update_scored_len(request_id, acc.scored_seq_len)
                            _record(
                                len(final_seq),
                                len(final_seq),
                                scored_before,
                                final_extra,
                                final_submit_ts,
                                final_priority,
                                0.0,
                                extra_calls,
                            )
                    elif state.student_done:
                        break
            finally:
                dyn_pacer.unregister_sequence(request_id)
        else:
            while True:
                seq = state.snapshot()
                student_done = state.student_done
                submit_len = follow_submit_len(len(seq), student_done, acc.scored_seq_len)
                if submit_len > acc.scored_seq_len:
                    gate_cost = 0
                    if gate is not None and not student_done:
                        if not gate.try_acquire(submit_len - acc.scored_seq_len):
                            # Wait for a slot; the Student finishing sends the final request right away.
                            if gate_wait_since is None:
                                gate_wait_since = time.time()
                            state.event.clear()
                            if not state.student_done:
                                await gate.wait_release_or(state.event)
                            continue
                        gate_cost = submit_len - acc.scored_seq_len
                    priority = follow_request_priority(student_done, prioritize_done)
                    if teacher_start_ts is None:
                        teacher_start_ts = time.time()
                    scored_before = acc.scored_seq_len
                    submit_ts = time.time()
                    gate_wait_s = submit_ts - gate_wait_since if gate_wait_since is not None else 0.0
                    gate_wait_since = None
                    payload = seq[:submit_len]
                    if validation_prefixes is not None:
                        validation_prefixes.append(list(payload))
                    hop = asyncio.ensure_future(
                        self._follow_forward(
                            payload,
                            request_id,
                            routing_key,
                            state,
                            priority,
                            skip_prefix_cache=acc.scored_seq_len == 0,
                        )
                    )
                    if gate_cost:
                        # A task can be cancelled before its coroutine starts.
                        hop.add_done_callback(lambda _task, cost=gate_cost: gate.release(cost))
                    final_seq = None
                    done_wait = None
                    try:
                        if overtake and not student_done:
                            done_wait = asyncio.ensure_future(state.done.wait())
                            await asyncio.wait({hop, done_wait}, return_when=asyncio.FIRST_COMPLETED)
                        if not hop.done() and state.student_done and overtake:
                            # Student finished while this mid hop is in flight: send the final
                            # request now instead of after the hop returns.
                            final_seq = state.snapshot()
                            final_priority = follow_request_priority(True, prioritize_done)
                            final_submit_ts = time.time()
                            final_extra = await self._follow_forward(
                                final_seq,
                                request_id,
                                routing_key,
                                state,
                                final_priority,
                                skip_prefix_cache=acc.scored_seq_len == 0,
                            )
                            if int(final_extra.get("num_cached_tokens") or 0) <= acc.scored_seq_len:
                                # Its rows start at or before what is stitched: it covers the hop.
                                hop.cancel()
                                await asyncio.gather(hop, return_exceptions=True)
                        extra = None if hop.cancelled() else await hop
                    finally:
                        pending_tasks = [task for task in (hop, done_wait) if task is not None and not task.done()]
                        for task in pending_tasks:
                            task.cancel()
                        if pending_tasks:
                            await asyncio.gather(*pending_tasks, return_exceptions=True)
                    extra_calls = 0
                    if extra is not None:
                        extra_calls = await self._apply_follow_extract(
                            acc, payload, extra, request_id, routing_key, state, priority
                        )
                    _record(len(seq), submit_len, scored_before, extra, submit_ts, priority, gate_wait_s, extra_calls)
                    if final_seq is not None:
                        # Final rows go last: the hop was dropped, or its rows are stitched because
                        # the final request read the blocks it computed.
                        scored_before = acc.scored_seq_len
                        extra_calls = await self._apply_follow_extract(
                            acc, final_seq, final_extra, request_id, routing_key, state, final_priority
                        )
                        _record(
                            len(final_seq),
                            len(final_seq),
                            scored_before,
                            final_extra,
                            final_submit_ts,
                            final_priority,
                            0.0,
                            extra_calls,
                        )
                elif state.student_done:
                    break
                else:
                    await _wait_for_follow_progress(state, acc.scored_seq_len)

        teacher_ids, teacher_logprobs = acc.finalize()
        if os.environ.get("FOPD_FOLLOW_VALIDATE") == "1" and not getattr(self, "_follow_validated", False):
            # One real one-shot comparison per worker, only in correctness runs.
            # Claim before awaiting so concurrent sequences do not all re-score.
            self._follow_validated = True
            check_ids, check_lps, check_extra = await self.compute_teacher_logprobs_single(
                state.snapshot(), state.multi_modal_data, state.mm_processor_kwargs, routing_key
            )
            assert teacher_ids.shape == check_ids.shape, "follow/one-shot shape mismatch"
            ids_sorted, order = teacher_ids[:-1].sort(dim=-1)
            check_sorted, check_order = check_ids[:-1].sort(dim=-1)
            assert torch.equal(ids_sorted, check_sorted), "follow/one-shot token IDs differ"
            delta = (teacher_logprobs[:-1].gather(-1, order) - check_lps[:-1].gather(-1, check_order)).abs().flatten()
            assert torch.isfinite(delta).all(), "non-finite follow/one-shot logprobs"
            report = {
                "request_id": request_id,
                "tokens": len(state.snapshot()),
                "mean_abs": delta.mean().item(),
                "p99_abs": torch.quantile(delta, 0.99).item(),
                "max_abs": delta.max().item(),
                "oneshot_cached_tokens": check_extra.get("num_cached_tokens"),
                "submitted_prefixes_match_final": all(
                    prefix == state.snapshot()[: len(prefix)] for prefix in validation_prefixes
                ),
            }
            if report["max_abs"] > 0.1:
                repeat_ids, repeat_lps, _ = await self.compute_teacher_logprobs_single(
                    state.snapshot(), state.multi_modal_data, state.mm_processor_kwargs, routing_key
                )
                repeat_sorted, repeat_order = repeat_ids[:-1].sort(dim=-1)
                assert torch.equal(check_sorted, repeat_sorted), "repeated one-shot token IDs differ"
                repeat_delta = (repeat_lps[:-1].gather(-1, repeat_order) - check_lps[:-1].gather(-1, check_order)).abs()
                report["oneshot_repeat_mean_abs"] = repeat_delta.mean().item()
                report["oneshot_repeat_max_abs"] = repeat_delta.max().item()
                per_token = (
                    (teacher_logprobs[:-1].gather(-1, order) - check_lps[:-1].gather(-1, check_order))
                    .abs()
                    .mean(dim=-1)
                )
                positions = per_token.topk(min(8, len(per_token))).indices.tolist()
                report["largest_differences"] = [[pos, per_token[pos].item()] for pos in positions]
                # Re-score the prefix that supplied the worst row without reading
                # KV cache. This distinguishes prefix-length arithmetic from a
                # bad stitched offset; a repeated full-sequence call cannot.
                worst_pos = positions[0]
                source_hop = next(
                    (
                        row
                        for row in reversed(request_log)
                        if row["num_cached"] is not None and row["num_cached"] <= worst_pos < row["payload_len"] - 1
                    ),
                    None,
                )
                if source_hop is not None:
                    prefix_len = source_hop["payload_len"]
                    prefix_ids, prefix_lps, _ = await self.compute_teacher_logprobs_single(
                        state.snapshot()[:prefix_len], state.multi_modal_data, state.mm_processor_kwargs, routing_key
                    )
                    prefix_sorted, prefix_order = prefix_ids[:-1].sort(dim=-1)
                    assert torch.equal(prefix_sorted, check_sorted[: prefix_len - 1]), "prefix token IDs differ"
                    prefix_values = prefix_lps[:-1].gather(-1, prefix_order)
                    prefix_vs_full = (prefix_values - check_lps[:-1].gather(-1, check_order)[: prefix_len - 1]).abs()
                    prefix_vs_follow = (prefix_values - teacher_logprobs[:-1].gather(-1, order)[: prefix_len - 1]).abs()
                    report["prefix_check"] = {
                        "length": prefix_len,
                        "position": worst_pos,
                        "prefix_vs_full_mean_abs": prefix_vs_full.mean().item(),
                        "prefix_vs_full_max_abs": prefix_vs_full.max().item(),
                        "at_position_prefix_vs_full": prefix_vs_full[worst_pos].mean().item(),
                        "at_position_prefix_vs_follow": prefix_vs_follow[worst_pos].mean().item(),
                    }
            logger.warning("Teacher follow one-shot comparison: %s", json.dumps(report))
            trace_dir = os.environ.get("FOPD_SAMPLE_TRACE_DIR")
            if trace_dir:
                os.makedirs(trace_dir, exist_ok=True)
                with open(os.path.join(trace_dir, "follow_validation.jsonl"), "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(report) + "\n")
        extra_out["teacher_start_ts"] = teacher_start_ts
        extra_out["teacher_done_ts"] = time.time()
        extra_out["teacher_num_requests"] = num_requests
        extra_out["teacher_last_cached_tokens"] = last_cached
        extra_out["teacher_last_prefill_s"] = last_prefill_s
        extra_out["teacher_first_prefill_s"] = first_prefill_s
        extra_out["teacher_requests"] = json.dumps(request_log)
        _dump_follow_request_log(request_id, request_log)
        return teacher_ids, teacher_logprobs, extra_out
