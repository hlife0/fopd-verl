# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Rectangle-based greedy Teacher follow coordinator.

Implements the MVP rectangle budget ``A = (B, T)`` with two-tier greedy filling
(``student_done`` first, then largest aligned ``pending_tokens`` first) and a
pipeline concurrency window ``W`` matched to PP depth.

The client window holds B * W sequences: incomplete rectangles use only their
actual width because vLLM can repack requests into different engine batches.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Optional

import ray

from verl.experimental.teacher_loop.teacher_follow import FOLLOW_KV_BLOCK_SIZE, follow_submit_len


def parse_dynamic_spec(value: str) -> list[tuple[float, int, int, int, float]]:
    """JSON rows: [min_active, B, T, engine_tokens, duty_pct].

    Thresholds in (0, 1) are fractions of this step's peak registered count;
    other nonnegative thresholds are absolute integers. Zero covers all active
    students; -1 is the mandatory drain row. Drain B=0 means no engine width cap,
    and T=0 submits the whole remaining prefix. No hardware sizes are assumed.
    """
    rows = json.loads(value)
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("Dynamic rectangle needs active and drain rows")
    result = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 5:
            raise ValueError("Dynamic rows must be [min_active, B, T, engine_tokens, duty_pct]")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in row):
            raise ValueError("Dynamic row values must be finite numbers")
        threshold, b, t, tokens, duty = row
        if threshold < 0 and threshold != -1 or threshold >= 1 and int(threshold) != threshold:
            raise ValueError("min_active must be -1, an integer count, or a fraction in (0, 1)")
        if any(int(x) != x for x in (b, t, tokens)) or b < 0 or tokens < 256 or not 0 <= duty <= 100:
            raise ValueError("Invalid dynamic rectangle budget")
        if threshold == -1:
            if t != 0 and t < FOLLOW_KV_BLOCK_SIZE + 1 or duty != 100:
                raise ValueError("Drain requires T=0 or T>=17 and duty=100")
        elif b == 0 or t < FOLLOW_KV_BLOCK_SIZE + 1:
            raise ValueError("Active tiers require B>0 and T>=17")
        result.append((float(threshold), int(b), int(t), int(tokens), float(duty)))
    thresholds = [r[0] for r in result]
    if len(set(thresholds)) != len(thresholds) or 0 not in thresholds or -1 not in thresholds:
        raise ValueError("Dynamic thresholds must be unique and include 0 (active) and -1 (drain)")
    return result


def write_rect_state(path: str, b: int, tokens: int) -> None:
    """Publish the local engine budget without exposing a partially written row."""
    temporary = f"{path}.tmp-{os.getpid()}"
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(f"{b} {tokens}\n")
    os.replace(temporary, path)


def get_rect_config_from_env(default_pp_size: int = 1) -> Optional[dict[str, Any]]:
    """Read rectangle scheduler settings from environment variables.

    Returns ``None`` unless both ``FOPD_RECT_B`` and ``FOPD_RECT_T`` are positive.
    """
    rect_b = int(os.environ.get("FOPD_RECT_B") or 0)
    rect_t = int(os.environ.get("FOPD_RECT_T") or 0)
    if rect_b <= 0 or rect_t <= 0:
        return None
    window = int(os.environ.get("FOPD_RECT_WINDOW") or 0)
    if window <= 0:
        window = max(int(default_pp_size), 1)
    if rect_t < FOLLOW_KV_BLOCK_SIZE + 1:
        raise ValueError("FOPD_RECT_T must be at least 17 to preserve KV block alignment")
    min_batch_tokens = int(os.environ.get("FOPD_RECT_MIN_BATCH_TOKENS") or 256)
    max_wait_ms = float(os.environ.get("FOPD_RECT_MAX_WAIT_MS") or 20.0)
    duty_fraction = float(os.environ.get("FOPD_RECT_DUTY_PCT", "100")) / 100
    config = {
        "rect_b": rect_b,
        "rect_t": rect_t,
        "window": window,
        "min_batch_tokens": min_batch_tokens,
        "max_wait_s": max_wait_ms / 1000.0,
        "duty_fraction": duty_fraction,
    }
    if spec := os.environ.get("FOPD_RECT_DYNAMIC_SPEC"):
        config.update(
            dynamic_spec=parse_dynamic_spec(spec),
            backlog_upgrade_tokens=int(os.environ.get("FOPD_RECT_BACKLOG_UPGRADE_TOKENS") or 0),
            state_file=os.environ.get("VERL_TEACHER_RECT_STATE_FILE"),
        )
    return config


def follow_submit_len_rect(
    seq_len: int,
    student_done: bool,
    scored_seq_len: int,
    rect_t: int,
    block_size: int = FOLLOW_KV_BLOCK_SIZE,
) -> int:
    """Compute next prefix length to send to Teacher, capped to at most ``rect_t`` new tokens.

    Preserves the ``16k + 1`` KV block boundary alignment of ``follow_submit_len``
    for any intermediate hop (including long finished sequences sliced by ``rect_t``).
    FOPD_RECT_FINAL_UNCAPPED=1 sends a finished sequence's remaining suffix in
    one request; the Teacher engine still enforces its per-step token budget.
    """
    if seq_len <= scored_seq_len:
        return 0
    if rect_t <= 0:
        return follow_submit_len(seq_len, student_done, scored_seq_len, block_size)
    if student_done:
        if os.environ.get("FOPD_RECT_FINAL_UNCAPPED") == "1" or seq_len - scored_seq_len <= rect_t:
            return seq_len
        capped = scored_seq_len + rect_t
        blocks = (capped - 1) // block_size * block_size
        if blocks > 0 and blocks + 1 > scored_seq_len:
            return blocks + 1
        return seq_len
    capped = min(seq_len, scored_seq_len + rect_t)
    return follow_submit_len(capped, False, scored_seq_len, block_size)


@dataclass
class _Candidate:
    seq_id: str
    scored_seq_len: int
    seq_len: int
    student_done: bool
    enqueue_ts: float


class RectangleQueueCore:
    """Pure-Python deterministic state machine for ``(B, T)`` greedy rectangle scheduling."""

    def __init__(
        self,
        rect_b: int,
        rect_t: int,
        window: int = 4,
        min_batch_tokens: int = 256,
        max_wait_s: float = 0.02,
        duty_fraction: float = 1.0,
        dynamic_spec: Optional[list] = None,
        backlog_upgrade_tokens: int = 0,
    ):
        self.rect_b = max(int(rect_b), 1)
        self.rect_t = max(int(rect_t), 1)
        self.window = max(int(window), 1)
        self.min_batch_tokens = max(0, int(min_batch_tokens))
        self.max_wait_s = max(0.0, float(max_wait_s))
        self.duty_fraction = float(duty_fraction)
        if not 0 <= self.duty_fraction <= 1:
            raise ValueError("Teacher rectangle duty fraction must be between 0 and 1")
        self.dynamic_spec = parse_dynamic_spec(json.dumps(dynamic_spec)) if dynamic_spec else []
        self.backlog_upgrade_tokens = max(0, int(backlog_upgrade_tokens))
        self.engine_b = self.rect_b
        self.engine_tokens = self.rect_b * self.rect_t

        self.registered: dict[str, bool] = {}  # seq_id -> student_done
        self.waiting: dict[str, _Candidate] = {}
        self.in_flight_batches: dict[int, set[str]] = {}
        self._next_batch_id = 1
        self.reset_stats()

    def reset_stats(self) -> None:
        self.peak_registered = len(self.registered)
        self._student_completion_seen = False
        self.tier_index: Optional[int] = None
        self._upgraded_base: Optional[int] = None
        self.tier_switches = 0
        self.tier_dispatches: dict[str, dict[str, int]] = {}
        self.tier_transitions: list[dict[str, Any]] = []
        self._burst_start: Optional[float] = None
        self._burst_remaining = self.rect_b * self.window
        self._cooldown_until = 0.0
        self.batches_dispatched = 0
        self.reqs_dispatched = 0
        self.tokens_dispatched = 0
        self.done_batches = 0
        self.fill_batches = 0
        self.timeout_batches = 0

    @property
    def num_unfinished_registered(self) -> int:
        return sum(1 for done in self.registered.values() if not done)

    @property
    def backlog_tokens(self) -> int:
        return sum(max(0, c.seq_len - c.scored_seq_len) for c in self.waiting.values())

    def refresh_budget(self) -> None:
        if not self.dynamic_spec:
            return
        active = self.num_unfinished_registered
        backlog = self.backlog_tokens
        ordered = sorted(
            range(len(self.dynamic_spec)),
            key=lambda i: (
                self.dynamic_spec[i][0] * self.peak_registered
                if 0 < self.dynamic_spec[i][0] < 1
                else self.dynamic_spec[i][0]
            ),
            reverse=True,
        )
        base_pos = next(
            pos
            for pos, i in enumerate(ordered)
            if active
            > (
                self.dynamic_spec[i][0] * self.peak_registered
                if 0 < self.dynamic_spec[i][0] < 1
                else self.dynamic_spec[i][0]
            )
        )
        # Registration arrives as separate RPCs. Until the first completion,
        # this is batch admission, not a genuine low-load tail. Protect it with
        # the highest-load tier instead of ramping through the sprint tiers.
        if active and not self._student_completion_seen:
            base_pos = 0
        base = ordered[base_pos]
        if self._upgraded_base != base:
            self._upgraded_base = None
        if active and self.backlog_upgrade_tokens and backlog > self.backlog_upgrade_tokens:
            # Keep the safety upgrade until the next load tier. This prevents
            # dispatches crossing the same backlog threshold from chattering.
            self._upgraded_base = base
        index = base
        if self._upgraded_base == base and base_pos + 1 < len(ordered) - 1:
            index = ordered[base_pos + 1]  # Never enter drain while Student is active.
        _, b, t, tokens, duty = self.dynamic_spec[index]
        self.engine_b, self.engine_tokens = b, tokens
        width = b or max(1, self.peak_registered, len(self.registered))
        if index != self.tier_index:
            if self.tier_index is not None:
                self.tier_switches += 1
            self.tier_index = index
            self.rect_b, self.rect_t, self.duty_fraction = width, t, duty / 100
            self._cooldown_until = 0.0
            self._burst_start = None
            self._burst_remaining = max(0, width * self.window - sum(map(len, self.in_flight_batches.values())))
            self.tier_transitions.append(
                {
                    "ts": time.time(),
                    "tier": index,
                    "n_active": active,
                    "peak_registered": self.peak_registered,
                    "backlog_tokens": backlog,
                    "b": b,
                    "t": t,
                    "engine_tokens": tokens,
                    "duty_pct": duty,
                }
            )
        if active == 0:
            self._cooldown_until = 0.0
            self._burst_remaining = width * self.window

    def register_sequence(self, seq_id: str) -> None:
        self.registered.setdefault(seq_id, False)
        self.peak_registered = max(self.peak_registered, len(self.registered))
        self.refresh_budget()

    def mark_sequence_done(self, seq_id: str) -> None:
        self._student_completion_seen = True
        self.registered[seq_id] = True
        self.peak_registered = max(self.peak_registered, len(self.registered))
        self.refresh_budget()

    def unregister_sequence(self, seq_id: str) -> None:
        if seq_id in self.registered:
            self._student_completion_seen = True
        self.registered.pop(seq_id, None)
        self.waiting.pop(seq_id, None)
        for batch_id in list(self.in_flight_batches):
            members = self.in_flight_batches[batch_id]
            if seq_id in members:
                members.discard(seq_id)
                if not members:
                    del self.in_flight_batches[batch_id]
        self._finish_burst_if_idle(time.monotonic())
        self.refresh_budget()

    def upsert_candidate(
        self,
        seq_id: str,
        scored_seq_len: int,
        seq_len: int,
        student_done: bool,
        now: float,
    ) -> None:
        if student_done:
            self.mark_sequence_done(seq_id)
        else:
            self.register_sequence(seq_id)
        prev = self.waiting.get(seq_id)
        enqueue_ts = prev.enqueue_ts if prev is not None else float(now)
        self.waiting[seq_id] = _Candidate(
            seq_id=seq_id,
            scored_seq_len=int(scored_seq_len),
            seq_len=int(seq_len),
            student_done=bool(student_done),
            enqueue_ts=enqueue_ts,
        )
        self.refresh_budget()

    def remove_candidate(self, seq_id: str) -> None:
        self.waiting.pop(seq_id, None)
        self.refresh_budget()

    def select_next_batch(self, now: float) -> tuple[Optional[int], list[tuple[str, int]], Optional[float]]:
        """Greedily pick up to ``rect_b`` sequences if window and fill/timeout conditions allow.

        Returns ``(batch_id, [(seq_id, submit_len), ...], retry_after_s)``.
        """
        self.refresh_budget()
        valid: list[tuple[_Candidate, int, int]] = []
        for cand in self.waiting.values():
            submit_len = follow_submit_len_rect(cand.seq_len, cand.student_done, cand.scored_seq_len, self.rect_t)
            new_tokens = submit_len - cand.scored_seq_len
            if new_tokens > 0:
                valid.append((cand, submit_len, new_tokens))
        if not valid:
            return None, [], None

        paced = self.duty_fraction < 1 and self.num_unfinished_registered > 0
        if paced:
            if self.duty_fraction == 0:
                return None, [], None  # Student completion calls _pump again.
            if now < self._cooldown_until:
                return None, [], max(0.001, self._cooldown_until - now)
            if self._burst_remaining <= 0:
                return None, [], None  # Drain this bounded PP window before resting.

        has_done = any(cand.student_done for cand, _, _ in valid)
        # The engine may repack partially filled client dispatches. Charge the
        # actual sequences against B * W, otherwise W singleton dispatches use
        # the entire window and can collapse PP into just one engine batch.
        available_slots = self.rect_b * self.window - sum(len(v) for v in self.in_flight_batches.values())
        if paced:
            available_slots = min(available_slots, self._burst_remaining)
        if available_slots <= 0:
            return None, [], None

        def _sort_key(item: tuple[_Candidate, int, int]):
            cand, _, new_tokens = item
            if cand.student_done:
                return (0, cand.enqueue_ts, -new_tokens)
            # Rank by the entire aligned backlog, before the rectangle's T cap.
            pending_end = follow_submit_len(cand.seq_len, False, cand.scored_seq_len)
            return (1, -(pending_end - cand.scored_seq_len), cand.enqueue_ts)

        valid.sort(key=_sort_key)
        top_b = valid[: min(self.rect_b, available_slots)]

        effective_b = max(1, min(self.rect_b, max(self.num_unfinished_registered, len(top_b))))
        target_tokens = min(self.min_batch_tokens, effective_b * self.rect_t)
        batch_tokens = sum(nt for _, _, nt in top_b)
        oldest_wait = max(max(0.0, float(now) - cand.enqueue_ts) for cand, _, _ in top_b)

        full_width_ready = len(top_b) >= effective_b and all(
            nt >= max(1, self.rect_t - FOLLOW_KV_BLOCK_SIZE) for _, _, nt in top_b
        )
        timed_out = oldest_wait >= self.max_wait_s
        filled = batch_tokens >= target_tokens or full_width_ready

        if not (has_done or filled or timed_out):
            return None, [], max(0.005, self.max_wait_s - oldest_wait)

        batch_id = self._next_batch_id
        self._next_batch_id += 1
        chosen: list[tuple[str, int]] = []
        members: set[str] = set()
        for cand, submit_len, _ in top_b:
            self.waiting.pop(cand.seq_id, None)
            chosen.append((cand.seq_id, submit_len))
            members.add(cand.seq_id)
        self.in_flight_batches[batch_id] = members
        if paced:
            if self._burst_start is None:
                self._burst_start = float(now)
            self._burst_remaining -= len(members)

        self.batches_dispatched += 1
        self.reqs_dispatched += len(chosen)
        self.tokens_dispatched += batch_tokens
        if self.dynamic_spec:
            counts = self.tier_dispatches.setdefault(
                str(self.tier_index), {"dispatches": 0, "requests": 0, "tokens": 0}
            )
            counts["dispatches"] += 1
            counts["requests"] += len(chosen)
            counts["tokens"] += batch_tokens
        if has_done:
            self.done_batches += 1
        elif filled:
            self.fill_batches += 1
        else:
            self.timeout_batches += 1
        return batch_id, chosen, None

    def _finish_burst_if_idle(self, now: float) -> None:
        if self.in_flight_batches or self._burst_start is None:
            return
        if 0 < self.duty_fraction < 1:
            busy = max(0.0, now - self._burst_start)
            self._cooldown_until = now + busy * (1 / self.duty_fraction - 1)
        self._burst_start = None
        self._burst_remaining = self.rect_b * self.window

    def release_slot(self, batch_id: int, seq_id: str, now: Optional[float] = None) -> bool:
        """Release one sequence's slot in ``batch_id``. Returns True if the batch is now empty."""
        self.refresh_budget()
        members = self.in_flight_batches.get(batch_id)
        if members is None:
            return False
        members.discard(seq_id)
        if not members:
            del self.in_flight_batches[batch_id]
            self._finish_burst_if_idle(time.monotonic() if now is None else now)
            return True
        return False

    def stats_snapshot(self) -> dict[str, Any]:
        avg_b = self.reqs_dispatched / self.batches_dispatched if self.batches_dispatched else 0.0
        avg_t = self.tokens_dispatched / self.reqs_dispatched if self.reqs_dispatched else 0.0
        return {
            "rect_b": self.rect_b,
            "rect_t": self.rect_t,
            "window": self.window,
            "min_batch_tokens": self.min_batch_tokens,
            "max_wait_s": self.max_wait_s,
            "duty_fraction": self.duty_fraction,
            "batches_dispatched": self.batches_dispatched,
            "reqs_dispatched": self.reqs_dispatched,
            "tokens_dispatched": self.tokens_dispatched,
            "avg_b_eff": round(avg_b, 3),
            "avg_t_eff": round(avg_t, 3),
            "done_batches": self.done_batches,
            "fill_batches": self.fill_batches,
            "timeout_batches": self.timeout_batches,
            "in_flight_batches": len(self.in_flight_batches),
            "in_flight_sequences": sum(len(v) for v in self.in_flight_batches.values()),
            "waiting_seqs": len(self.waiting),
            **(
                {
                    "peak_registered": self.peak_registered,
                    "n_active": self.num_unfinished_registered,
                    "backlog_tokens": self.backlog_tokens,
                    "dynamic_spec": self.dynamic_spec,
                    "tier_switches": self.tier_switches,
                    "tier_dispatches": self.tier_dispatches,
                    "tier_transitions": self.tier_transitions,
                }
                if self.dynamic_spec
                else {}
            ),
        }


@ray.remote
class TeacherRectangleCoordinator:
    """Async Ray actor coordinating ``(B, T)`` Teacher follow batches across AgentLoop workers."""

    def __init__(
        self,
        rect_b: int,
        rect_t: int,
        window: int = 4,
        min_batch_tokens: int = 256,
        max_wait_s: float = 0.02,
        trace_dir: Optional[str] = None,
        duty_fraction: float = 1.0,
        dynamic_spec: Optional[list] = None,
        backlog_upgrade_tokens: int = 0,
        state_file: Optional[str] = None,
    ):
        self.core = RectangleQueueCore(
            rect_b=rect_b,
            rect_t=rect_t,
            window=window,
            min_batch_tokens=min_batch_tokens,
            max_wait_s=max_wait_s,
            duty_fraction=duty_fraction,
            dynamic_spec=dynamic_spec,
            backlog_upgrade_tokens=backlog_upgrade_tokens,
        )
        self.state_file = state_file
        self._published_budget = None
        self.trace_dir = trace_dir
        self._waiters: dict[str, asyncio.Future[tuple[int, int]]] = {}
        self._retry_handle: Optional[asyncio.TimerHandle] = None
        self._step_idx = 0
        self._drain_file = os.environ.get("FOPD_RECT_DRAIN_FILE")
        self._drain_mode: Optional[bool] = None

    def _update_drain_mode(self) -> None:
        if not self._drain_file:
            return
        full = self.core.num_unfinished_registered == 0
        if full == self._drain_mode:
            return
        if full:
            with open(self._drain_file, "w"):
                pass
        else:
            try:
                os.unlink(self._drain_file)
            except FileNotFoundError:
                pass
        self._drain_mode = full

    def _cancel_retry_timer(self) -> None:
        if self._retry_handle is not None:
            self._retry_handle.cancel()
            self._retry_handle = None

    def _flush_step_stats_if_idle(self) -> None:
        if self.core.registered or self.core.batches_dispatched == 0:
            return
        self._step_idx += 1
        snap = self.core.stats_snapshot()
        snap["step_idx"] = self._step_idx
        snap["ts"] = time.time()
        if self.trace_dir:
            os.makedirs(self.trace_dir, exist_ok=True)
            path = os.path.join(self.trace_dir, "rect_scheduler_stats.jsonl")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(snap) + "\n")
        self.core.reset_stats()

    def _pump(self) -> None:
        self._update_drain_mode()
        self._cancel_retry_timer()
        now = time.monotonic()
        while True:
            self.core.refresh_budget()
            self._publish_budget()
            batch_id, chosen, retry_after = self.core.select_next_batch(now)
            if batch_id is None:
                if retry_after is not None:
                    loop = asyncio.get_running_loop()
                    self._retry_handle = loop.call_later(retry_after, self._pump)
                return
            for seq_id, submit_len in chosen:
                fut = self._waiters.pop(seq_id, None)
                if fut is None or fut.done():
                    self.core.release_slot(batch_id, seq_id)
                else:
                    fut.set_result((batch_id, submit_len))

    def register_sequence(self, seq_id: str) -> None:
        self.core.register_sequence(seq_id)
        self._update_drain_mode()
        self._publish_budget()

    def _publish_budget(self) -> None:
        if not self.core.dynamic_spec or not self.state_file:
            return
        budget = (self.core.engine_b, self.core.engine_tokens)
        if budget != self._published_budget:
            write_rect_state(self.state_file, *budget)
            self._published_budget = budget

    def mark_sequence_done(self, seq_id: str) -> None:
        self.core.mark_sequence_done(seq_id)
        self._pump()

    def unregister_sequence(self, seq_id: str) -> None:
        fut = self._waiters.pop(seq_id, None)
        if fut is not None and not fut.done():
            fut.cancel()
        self.core.unregister_sequence(seq_id)
        self._pump()
        self._flush_step_stats_if_idle()

    def update_candidate(
        self,
        seq_id: str,
        scored_seq_len: int,
        seq_len: int,
        student_done: bool,
    ) -> None:
        if seq_id not in self._waiters:
            if student_done:
                self.core.mark_sequence_done(seq_id)
                self._pump()  # Immediately lift pacing when the final Student finishes.
            return
        self.core.upsert_candidate(seq_id, scored_seq_len, seq_len, student_done, time.monotonic())
        self._pump()

    async def acquire_slot(
        self,
        seq_id: str,
        scored_seq_len: int,
        seq_len: int,
        student_done: bool,
    ) -> tuple[int, int]:
        prev = self._waiters.pop(seq_id, None)
        if prev is not None and not prev.done():
            prev.cancel()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[int, int]] = loop.create_future()
        self._waiters[seq_id] = fut
        self.core.upsert_candidate(seq_id, scored_seq_len, seq_len, student_done, time.monotonic())
        self._pump()
        try:
            return await fut
        except BaseException:
            if self._waiters.get(seq_id) is fut:
                self._waiters.pop(seq_id, None)
            if fut.done() and not fut.cancelled():
                batch_id, _ = fut.result()
                self.core.release_slot(batch_id, seq_id)
            else:
                self.core.remove_candidate(seq_id)
            self._pump()
            raise

    def cancel_or_release(self, seq_id: str, batch_id: Optional[int] = None) -> None:
        fut = self._waiters.pop(seq_id, None)
        if fut is not None and not fut.done():
            fut.cancel()
        self.core.remove_candidate(seq_id)
        if batch_id is not None:
            self.core.release_slot(int(batch_id), seq_id)
        self._pump()

    def get_stats(self) -> dict[str, Any]:
        return self.core.stats_snapshot()
