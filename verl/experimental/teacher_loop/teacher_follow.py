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
"""Stitch suffix-only Teacher prompt_logprobs onto a growing Student prefix.

vLLM `prompt_logprobs` is shift-1 (row i scores token i+1) and always appends a
dummy last row. With `skip_reading_prefix_cache=False`, cached prefix rows are
omitted. This module maps each extract onto `teacher[0:seq_len]` so Actor still
sees the same packed fields as a one-shot Teacher call.

Idle signal is this sequence's previous Teacher request finishing — not a
whole-GPU barrier. Payload is always the full prefix; compute should land on
the uncached suffix.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Optional

import torch

# vLLM prefix cache is stored in token blocks and only full blocks are reused.
# Mid-follow requests send whole blocks plus one token: that token's block stays
# partial and uncached, so the next request recomputes it and scores the dummy
# last row of this request against the Student's actual next token.
FOLLOW_KV_BLOCK_SIZE = 16

# vLLM priority scheduling serves smaller values first. With
# distillation.teacher_follow_priority, mid-follow hops take this value and
# requests for finished Student sequences keep the default 0, so a finished
# sample is scored before prefixes of sequences that are still decoding.
FOLLOW_MID_PRIORITY = 1

# Follow-only fields written onto extra_fields / TransferQueue tags.
TEACHER_FOLLOW_TRACE_KEYS = (
    "teacher_num_requests",
    "teacher_last_cached_tokens",
    "teacher_last_prefill_s",
    "teacher_first_prefill_s",
)

# Engine timings already produced by the vLLM server under student_* names.
_ENGINE_TIMING_MAP = (
    ("teacher_submit_ts", "student_submit_ts"),
    ("teacher_first_token_ts", "student_first_token_ts"),
    ("teacher_last_token_ts", "student_last_token_ts"),
    ("teacher_engine_queue_s", "engine_queue_s"),
    ("teacher_engine_prefill_s", "engine_prefill_s"),
    ("teacher_engine_decode_s", "engine_decode_s"),
)

TEACHER_EXTRA_KEYS = (
    "teacher_start_ts",
    "teacher_done_ts",
    *(dst for dst, _ in _ENGINE_TIMING_MAP),
    *TEACHER_FOLLOW_TRACE_KEYS,
)


def copy_teacher_engine_timings(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Copy vLLM server timings onto Teacher extra_fields (student_* → teacher_*)."""
    for dst_key, src_key in _ENGINE_TIMING_MAP:
        dst[dst_key] = src.get(src_key)


def merge_teacher_extra(dst: dict[str, Any], src: Optional[dict[str, Any]]) -> None:
    """Copy Teacher extra keys that are present on the follow/one-shot result."""
    if not src:
        return
    for key in TEACHER_EXTRA_KEYS:
        if key in src:
            dst[key] = src[key]


def _as_row_lists(rows: Any) -> list[list[Any]]:
    if rows is None:
        return []
    if isinstance(rows, torch.Tensor):
        return rows.tolist()
    return [list(row) for row in rows]


def unpack_teacher_extract(extra: dict[str, Any]) -> tuple[list[list[Any]], list[list[Any]], Any, Any, int]:
    """Read prompt_logprobs extract + optional decode top-k from server extra_fields."""
    extracted_ids = _as_row_lists(extra.get("prompt_ids"))
    extracted_lps = _as_row_lists(extra.get("prompt_logprobs"))
    decode_ids = extra.get("decode_topk_ids")
    decode_lps = extra.get("decode_topk_logprobs")
    if decode_ids is not None:
        decode_ids = list(decode_ids)
    if decode_lps is not None:
        decode_lps = list(decode_lps)
    num_cached = int(extra.get("num_cached_tokens") or 0)
    return extracted_ids, extracted_lps, decode_ids, decode_lps, num_cached


def valid_teacher_rows(
    seq_len: int,
    num_cached: int,
    extracted_ids: list[list[int]],
    extracted_lps: list[list[float]],
) -> tuple[int, list[list[int]], list[list[float]]]:
    """Map an engine extract to (start, real_ids, real_lps) for teacher[start:seq_len-1].

    Three shapes show up:
    - full-length extract (`n == seq_len`): prefix rows may be zeros; skip `num_cached`
    - suffix-only extract (`n == seq_len - cached`): drop the dummy last row
    - otherwise: treat as dummy-terminated suffix aligned to the end
    """
    n = len(extracted_ids)
    cached = max(int(num_cached or 0), 0)
    if n == 0:
        return min(cached, max(seq_len - 1, 0)), [], []
    if n == seq_len:
        start = min(cached, max(seq_len - 1, 0))
        return start, extracted_ids[start : seq_len - 1], extracted_lps[start : seq_len - 1]
    if cached and n == seq_len - cached:
        return cached, extracted_ids[:-1], extracted_lps[:-1]
    real_ids = extracted_ids[:-1]
    real_lps = extracted_lps[:-1]
    start = max(seq_len - 1 - len(real_ids), 0)
    return start, real_ids, real_lps


# Keep the previous private name so existing tests can import either.
_valid_teacher_rows = valid_teacher_rows


def follow_submit_len(
    seq_len: int,
    student_done: bool,
    scored_seq_len: int,
    block_size: int = FOLLOW_KV_BLOCK_SIZE,
    min_hop: Optional[int] = None,
) -> int:
    """How many prefix tokens to send. 0 means wait.

    While Student is decoding, send whole KV blocks plus one token (see
    FOLLOW_KV_BLOCK_SIZE); the rest waits. After Student finishes, send the
    remaining full prefix. With FOPD_FOLLOW_MIN_HOP=N (or ``min_hop``), a
    mid-follow hop also waits until it carries at least N new tokens.
    """
    if seq_len <= scored_seq_len:
        return 0
    if student_done:
        return seq_len
    blocks = (seq_len - 1) // block_size * block_size
    if blocks == 0 or blocks + 1 <= scored_seq_len:
        return 0
    hop_floor = int(os.environ.get("FOPD_FOLLOW_MIN_HOP") or 0) if min_hop is None else int(min_hop)
    if blocks + 1 - scored_seq_len < hop_floor:
        return 0
    return blocks + 1


def should_submit_follow(
    new_tokens: int,
    student_done: bool,
    scored_seq_len: int,
    block_size: int = FOLLOW_KV_BLOCK_SIZE,
) -> bool:
    """Whether to submit the next Teacher request for this sequence."""
    if new_tokens <= 0:
        return False
    return follow_submit_len(scored_seq_len + new_tokens, student_done, scored_seq_len, block_size) > scored_seq_len


_should_submit_follow = should_submit_follow


def follow_request_priority(student_done: bool, prioritize_done: bool) -> int:
    """vLLM priority for a follow request: finished sequences go first when enabled."""
    if prioritize_done and not student_done:
        return FOLLOW_MID_PRIORITY
    return 0


class FollowMidGate:
    """Cap mid-follow Teacher requests in flight from one AgentLoop worker.

    Requests for finished Student sequences never take a slot. A mid hop is
    admitted while the in-flight hop count stays within `max_requests` and the
    new tokens they carry within `max_tokens` (0 disables a cap); one hop is
    always admitted when none is in flight, so an oversized hop cannot stall.
    """

    def __init__(self, max_requests: int = 0, max_tokens: int = 0):
        self.max_requests = int(max_requests)
        self.max_tokens = int(max_tokens)
        self.requests = 0
        self.tokens = 0
        self._waiters: list[asyncio.Future] = []

    def try_acquire(self, cost: int) -> bool:
        if self.requests:
            if self.max_requests and self.requests >= self.max_requests:
                return False
            if self.max_tokens and self.tokens + cost > self.max_tokens:
                return False
        self.requests += 1
        self.tokens += cost
        return True

    def release(self, cost: int) -> None:
        self.requests -= 1
        self.tokens -= cost
        waiters, self._waiters = self._waiters, []
        for fut in waiters:
            if not fut.done():
                fut.set_result(None)

    async def wait_release_or(self, event: asyncio.Event) -> None:
        """Return after the next release, or once `event` is set."""
        fut = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        event_wait = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({fut, event_wait}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            event_wait.cancel()
            if fut in self._waiters:
                self._waiters.remove(fut)


class TeacherFollowGapError(RuntimeError):
    """Prefix cache hid rows this trajectory has not scored yet."""

    def __init__(self, message: str, compute_start: int = 0):
        super().__init__(message)
        self.compute_start = int(compute_start)


class TeacherFollowAccumulator:
    """Stitch suffix-only Teacher rows onto a growing sequence.

    `filled_real` is the first index that is still the dummy last-row (or
    unfilled). Decode top-k from request N fills that boundary when request
    N+1 caches the entire previous prefix.
    """

    def __init__(self, width: int):
        self.width = int(width)
        self.ids: list[list[int]] = []
        self.lps: list[list[float]] = []
        self.filled_real = 0
        self.pending_ids: Optional[list[int]] = None
        self.pending_lps: Optional[list[float]] = None
        self.scored_seq_len = 0

    def _resize(self, seq_len: int) -> None:
        pad_ids = [0] * self.width
        pad_lps = [0.0] * self.width
        while len(self.ids) < seq_len:
            self.ids.append(list(pad_ids))
            self.lps.append(list(pad_lps))

    def _use_full_extract_if_needed(
        self,
        start: int,
        seq_len: int,
        extracted_ids: list[list[int]],
        extracted_lps: list[list[float]],
        real_ids: list[list[int]],
        real_lps: list[list[float]],
    ) -> tuple[int, list[list[int]], list[list[float]]]:
        # Some requests still return a full-length extract. If cache jumped past
        # filled_real, take rows from there instead of leaving a hole.
        if start > self.filled_real + 1 and len(extracted_ids) == seq_len:
            start = self.filled_real
            return start, extracted_ids[start : seq_len - 1], extracted_lps[start : seq_len - 1]
        return start, real_ids, real_lps

    def _close_adjacent_boundary(self, start: int, seq_len: int, num_cached: int, extract_rows: int) -> None:
        if start <= self.filled_real:
            return
        if start == self.filled_real + 1:
            # Dummy last row of the previous request. Prefer decode top-k;
            # otherwise leave zeros rather than treating this as an unscored hole.
            if self.pending_ids is not None and self.pending_lps is not None:
                self.ids[self.filled_real] = list(self.pending_ids)
                self.lps[self.filled_real] = list(self.pending_lps)
            self.filled_real += 1
            return
        raise TeacherFollowGapError(
            f"Teacher follow gap: filled_real={self.filled_real} compute_start={start} "
            f"seq_len={seq_len} num_cached={num_cached} pending={self.pending_ids is not None} "
            f"extract_rows={extract_rows}",
            compute_start=start,
        )

    def apply(
        self,
        seq_len: int,
        num_cached: int,
        extracted_ids: list[list[int]],
        extracted_lps: list[list[float]],
        decode_ids: Optional[list[int]],
        decode_lps: Optional[list[float]],
    ) -> None:
        if seq_len <= 0:
            return
        start, real_ids, real_lps = valid_teacher_rows(seq_len, num_cached, extracted_ids, extracted_lps)
        self._resize(seq_len)
        start, real_ids, real_lps = self._use_full_extract_if_needed(
            start, seq_len, extracted_ids, extracted_lps, real_ids, real_lps
        )
        self._close_adjacent_boundary(start, seq_len, num_cached, len(extracted_ids))
        for offset, (row_ids, row_lps) in enumerate(zip(real_ids, real_lps, strict=False)):
            pos = start + offset
            if pos >= seq_len - 1:
                break
            self.ids[pos] = list(row_ids)
            self.lps[pos] = list(row_lps)
        self.filled_real = max(self.filled_real, min(start + len(real_ids), seq_len - 1))
        self.ids[seq_len - 1] = [0] * self.width
        self.lps[seq_len - 1] = [0.0] * self.width
        if decode_ids is not None and decode_lps is not None:
            self.pending_ids = list(decode_ids)
            self.pending_lps = list(decode_lps)
        self.scored_seq_len = seq_len

    def finalize(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.ids:
            width = self.width
            return (
                torch.zeros((0, width), dtype=torch.int32),
                torch.zeros((0, width), dtype=torch.float32),
            )
        return (
            torch.tensor(self.ids, dtype=torch.int32),
            torch.tensor(self.lps, dtype=torch.float32),
        )


class StudentTokenState:
    """In-process snapshot shared by Student generate() and the Teacher follow loop."""

    def __init__(self):
        self.prompt_ids: list[int] = []
        self.response_ids: list[int] = []
        self.multi_modal_data: Optional[dict[str, Any]] = None
        self.mm_processor_kwargs: Optional[dict[str, Any]] = None
        self.student_done = False
        self.event = asyncio.Event()
        self.ready = asyncio.Event()
        self.done = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        self._on_change: Optional[Callable[[], None]] = None

    def _notify_change(self) -> None:
        cb = self._on_change
        if cb is not None:
            cb()

    def set_prompt(
        self,
        prompt_ids: list[int],
        multi_modal_data: Optional[dict[str, Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        self.prompt_ids = list(prompt_ids)
        self.multi_modal_data = multi_modal_data
        self.mm_processor_kwargs = mm_processor_kwargs
        self._notify_change()
        self.ready.set()
        self.event.set()

    def update_response(self, token_ids: list[int]) -> None:
        # Token-stream RPCs can arrive late or out of order. Never shrink;
        # generate()'s in-process result is the longest list.
        if len(token_ids) < len(self.response_ids):
            return
        self.response_ids = list(token_ids)
        self._notify_change()
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            self.event.set()
        else:
            self.loop.call_soon_threadsafe(self.event.set)

    def mark_done(self) -> None:
        self.student_done = True
        self._notify_change()
        self.done.set()
        self.event.set()

    def snapshot(self) -> list[int]:
        return list(self.prompt_ids) + list(self.response_ids)
