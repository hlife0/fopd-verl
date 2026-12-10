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
"""Zero-RPC N_active-aware Teacher dynamic budget pacer backed by local /tmp mmap.

Coordinates multiple AgentLoopWorker processes on a node without any Ray actor RPC:
- Each worker writes its own 40-byte slot (active unfinished count, registered count,
  unscored backlog tokens, ready aligned mid-follow tokens, and in-flight mid-follow tokens),
  recomputed directly from live sequence entries so cancellations cannot leak counts.
- Global N_active and Backlog are summed across worker slots in nanoseconds.
- Client mid-follow admission links three controls by active ratio r = N_active / B:
    1) duty-cycle ceiling d_max(N_active) via burst token pacing (interval tau / d_max),
    2) minimum hop h(N_active) and dispatchable pool threshold M_min(N_active),
    3) engine per-step token ceiling M_max(N_active) published atomically on tier changes.
- Backlog > B_safe(N_active) temporarily lifts d_max up to 1.0 until backlog recedes.
- Finished Student sequences (student_done == True) bypass h, M_min, and d_max completely.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import mmap
import os
import struct
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

from verl.experimental.teacher_loop.teacher_follow import (
    FOLLOW_KV_BLOCK_SIZE,
    StudentTokenState,
    follow_submit_len,
)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback uses process-local lock
    _fcntl = None

_MMAP_BYTES = 4096
_HEADER_BYTES = 256
_SLOT_STRIDE = 40
_MAX_WORKERS = (_MMAP_BYTES - _HEADER_BYTES) // _SLOT_STRIDE  # 96 workers
_SLOT_STRUCT = struct.Struct("<qqqqq")
_TIER_STAT_STRUCT = struct.Struct("<qqqq")

# Header int64 offsets (0 .. 255)
_OFF_STEP_IDX = 0
_OFF_COMPLETION_SEEN = 8
_OFF_PEAK_REGISTERED = 16
_OFF_PUBLISHED_M_MAX = 24
_OFF_BURST_START_NS = 32
_OFF_BURST_USED = 40
_OFF_NEXT_BURST_NS = 48
_OFF_PEAK_BACKLOG = 56
_OFF_SAFETY_TRIGGERS = 64
_OFF_ACTIVE_TIER = 72
_OFF_TIER_ENTER_NS = 80
_OFF_STEP_HAD_WORK = 88
_OFF_SAFETY_ACTIVE = 96
_OFF_TIER_SWITCHES = 104
_OFF_SAFETY_DISPATCHES = 112
_OFF_DONE_TOKENS = 120
_OFF_TIER_STATS_BASE = 128  # 3 tiers * 32 bytes = 96 bytes (128 .. 224)

_PROCESS_LOCKS: dict[str, threading.Lock] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()

# Default H800 real-4K trace-calibrated 3-tier specification (Job 863351, dgx-38):
# [r_min, m_max, d_max, h, m_min, tau_ms]
DEFAULT_DYN_TIERS: list[list[float]] = [
    [0.6875, 1024, 0.25, 512, 1024, 28.0],
    [0.3750, 2048, 0.65, 256, 1536, 54.0],
    [0.0000, 2048, 1.00, 64, 0, 54.0],
]
DEFAULT_B_SAFE_MAX = 155648
DEFAULT_B_SAFE_FLOOR = 49152
_SYNC_RESP_STRIDE = 64
_MAX_DONE_COOLDOWN_HORIZON_S = 0.35


@dataclass(frozen=True)
class DynamicBudgetTier:
    r_min: float
    m_max: int
    d_max: float
    h: int
    m_min: int
    tau_ms: float

    @property
    def tau_s(self) -> float:
        return self.tau_ms / 1000.0


def parse_dyn_tiers(spec: str | list[Any]) -> list[DynamicBudgetTier]:
    """Parse 3-tier dynamic specification: ``[[r_min, m_max, d_max, h, m_min, tau_ms], ...]``."""
    raw = json.loads(spec) if isinstance(spec, str) else spec
    if not isinstance(raw, list) or not (1 <= len(raw) <= 3):
        raise ValueError("FOPD_DYN_TIERS must be a list of 1 to 3 tier rows")
    tiers: list[DynamicBudgetTier] = []
    for row in raw:
        if not isinstance(row, (list, tuple)) or len(row) not in (5, 6):
            raise ValueError("Each tier row must be [r_min, m_max, d_max, h, m_min[, tau_ms]]")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in row):
            raise ValueError("Tier values must be finite numbers")
        r_min, m_max, d_max, h, m_min = (
            float(row[0]),
            int(row[1]),
            float(row[2]),
            int(row[3]),
            int(row[4]),
        )
        tau_ms = float(row[5]) if len(row) == 6 else round(m_max / 30.0, 2)
        if not (0.0 <= r_min <= 1.0):
            raise ValueError(f"r_min must be in [0, 1], got {r_min}")
        if m_max < 256 or not (0.0 < d_max <= 1.0) or h < 0 or m_min < 0 or tau_ms <= 0.0:
            raise ValueError(f"Invalid dynamic tier parameters: {row}")
        tiers.append(DynamicBudgetTier(r_min=r_min, m_max=m_max, d_max=d_max, h=h, m_min=m_min, tau_ms=tau_ms))
    tiers.sort(key=lambda t: t.r_min, reverse=True)
    if len({t.r_min for t in tiers}) != len(tiers) or tiers[-1].r_min != 0.0:
        raise ValueError("Tier r_min values must be unique and include 0.0 as the lowest active tier")
    return tiers


def write_dyn_budget_state(path: str, m_max: int) -> None:
    """Atomically publish ``M_max(N_active)`` to local disk for the vLLM Scheduler."""
    if int(m_max) < 256:
        raise ValueError(f"Dynamic M_max must be >= 256, got {m_max}")
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(f"{int(m_max)}\n")
    os.replace(tmp, path)


def init_dyn_mmap_file(path: str) -> str:
    """Create or reset a 4096-byte zeroed shared state file for DynamicTeacherPacer."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"\x00" * _MMAP_BYTES)
        fh.flush()
    return path


def get_dyn_budget_config_from_env() -> Optional[dict[str, Any]]:
    """Return dynamic budget settings when ``FOPD_DYN_BUDGET=1``, else ``None``."""
    if os.environ.get("FOPD_DYN_BUDGET") != "1":
        return None
    spec_str = os.environ.get("FOPD_DYN_TIERS")
    tiers = parse_dyn_tiers(spec_str) if spec_str else parse_dyn_tiers(DEFAULT_DYN_TIERS)
    dynamic_engine_m = os.environ.get("FOPD_DYN_ENGINE_M", "1") != "0"
    fixed_m = int(os.environ.get("FOPD_DYN_FIXED_M") or 0)
    if not dynamic_engine_m and fixed_m <= 0:
        fixed_m = tiers[0].m_max
    b_safe_max = int(os.environ.get("FOPD_DYN_B_SAFE_MAX", str(DEFAULT_B_SAFE_MAX)))
    b_safe_floor = int(os.environ.get("FOPD_DYN_B_SAFE_FLOOR", str(DEFAULT_B_SAFE_FLOOR)))
    batch_size = int(os.environ.get("FOPD_DYN_BATCH_SIZE") or os.environ.get("TRAIN_BATCH_SIZE") or 96)
    max_coalesce_wait_ms = float(os.environ.get("FOPD_DYN_MAX_COALESCE_MS", "200.0"))
    burst_window_ms = float(os.environ.get("FOPD_DYN_BURST_WINDOW_MS", "8.0"))
    tail_low_h_r = float(os.environ.get("FOPD_DYN_TAIL_LOW_H_R", "0.10"))
    inflight_window = int(os.environ.get("FOPD_DYN_INFLIGHT_WINDOW", "6"))
    charge_done_tokens = os.environ.get("FOPD_DYN_CHARGE_DONE", "1") != "0"
    return {
        "tiers": [
            [t.r_min, t.m_max, t.d_max, t.h, t.m_min, t.tau_ms]
            for t in tiers
        ],
        "dynamic_engine_m": dynamic_engine_m,
        "fixed_m": fixed_m,
        "b_safe_max": b_safe_max,
        "b_safe_floor": b_safe_floor,
        "batch_size": batch_size,
        "max_coalesce_wait_s": max_coalesce_wait_ms / 1000.0,
        "burst_window_s": burst_window_ms / 1000.0,
        "tail_low_h_r": tail_low_h_r,
        "inflight_window": inflight_window,
        "charge_done_tokens": charge_done_tokens,
        "mmap_file": os.environ.get("VERL_TEACHER_DYN_MMAP_FILE"),
        "state_file": os.environ.get("VERL_TEACHER_DYN_STATE_FILE"),
    }


@dataclass
class _LocalSeqEntry:
    seq_id: str
    state: StudentTokenState
    scored_seq_len: int = 0
    in_flight_mid: bool = False
    inflight_mid_tokens: int = 0
    last_synced_resp_len: int = 0
    last_synced_done: bool = False
    prev_on_change: Optional[Callable[[], None]] = None


class DynamicTeacherPacer:
    """Lock-free per-worker slot aggregator + shared burst duty pacer across AgentLoop workers."""

    def __init__(
        self,
        tiers: list[Any] | str,
        *,
        mmap_file: Optional[str] = None,
        state_file: Optional[str] = None,
        worker_idx: int = 0,
        num_workers: int = 1,
        batch_size: int = 96,
        b_safe_max: int = DEFAULT_B_SAFE_MAX,
        b_safe_floor: int = DEFAULT_B_SAFE_FLOOR,
        dynamic_engine_m: bool = True,
        fixed_m: int = 0,
        max_coalesce_wait_s: float = 0.20,
        burst_window_s: float = 0.008,
        tail_low_h_r: float = 0.10,
        inflight_window: int = 6,
        charge_done_tokens: bool = True,
        trace_dir: Optional[str] = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ):
        self.tiers = parse_dyn_tiers(tiers)
        self.worker_idx = int(worker_idx)
        self.num_workers = max(1, int(num_workers))
        if not (0 <= self.worker_idx < _MAX_WORKERS) or self.num_workers > _MAX_WORKERS:
            raise ValueError(f"worker_idx={self.worker_idx} / num_workers={self.num_workers} exceeds {_MAX_WORKERS}")
        self.batch_size = max(1, int(batch_size))
        self.b_safe_max = max(0, int(b_safe_max))
        self.b_safe_floor = max(0, int(b_safe_floor))
        self.dynamic_engine_m = bool(dynamic_engine_m)
        self.fixed_m = int(fixed_m)
        self.max_coalesce_wait_s = max(0.0, float(max_coalesce_wait_s))
        self.burst_window_ns = max(0, round(float(burst_window_s) * 1e9))
        self.tail_low_h_r = max(0.0, float(tail_low_h_r))
        self.inflight_window = max(0, int(inflight_window))
        self.charge_done_tokens = bool(charge_done_tokens)
        self._max_tier_m = max(t.m_max for t in self.tiers) if self.dynamic_engine_m else (self.fixed_m or self.tiers[-1].m_max)
        self._max_tier_tau_s = max(t.tau_s for t in self.tiers)
        self.trace_dir = trace_dir
        self.state_file = state_file
        self._clock_ns = clock_ns

        if mmap_file is None:
            fd, auto_path = tempfile.mkstemp(prefix="fopd-dyn-mmap-", suffix=".bin")
            os.close(fd)
            init_dyn_mmap_file(auto_path)
            self.mmap_file = auto_path
            self._owns_temp_mmap = True
        else:
            if not os.path.exists(mmap_file) or os.path.getsize(mmap_file) < _MMAP_BYTES:
                init_dyn_mmap_file(mmap_file)
            self.mmap_file = mmap_file
            self._owns_temp_mmap = False

        self._fd = os.open(self.mmap_file, os.O_RDWR)
        self._mm = mmap.mmap(self._fd, _MMAP_BYTES, access=mmap.ACCESS_WRITE)
        with _PROCESS_LOCKS_GUARD:
            self._thread_lock = _PROCESS_LOCKS.setdefault(os.path.abspath(self.mmap_file), threading.Lock())

        self._local_seqs: dict[str, _LocalSeqEntry] = {}
        self._waiting_ready_tokens: dict[str, int] = {}

        # Ensure initial engine state is recorded in header once
        with self._header_lock():
            if self._read_i64(_OFF_TIER_ENTER_NS) == 0:
                self._write_i64(_OFF_TIER_ENTER_NS, self._clock_ns())
            if self.dynamic_engine_m and self.state_file and self._read_i64(_OFF_PUBLISHED_M_MAX) == 0:
                init_m = self.tiers[0].m_max
                write_dyn_budget_state(self.state_file, init_m)
                self._write_i64(_OFF_PUBLISHED_M_MAX, init_m)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            with contextlib.suppress(Exception):
                self._mm.close()
            self._mm = None
        if getattr(self, "_fd", None) is not None:
            with contextlib.suppress(OSError):
                os.close(self._fd)
            self._fd = None
        if getattr(self, "_owns_temp_mmap", False):
            with contextlib.suppress(OSError):
                os.unlink(self.mmap_file)
            self._owns_temp_mmap = False

    def __del__(self):
        self.close()

    @contextlib.contextmanager
    def _header_lock(self):
        with self._thread_lock:
            if _fcntl is not None and self._fd is not None:
                _fcntl.flock(self._fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                if _fcntl is not None and self._fd is not None:
                    _fcntl.flock(self._fd, _fcntl.LOCK_UN)

    def _read_i64(self, offset: int) -> int:
        return struct.unpack_from("<q", self._mm, offset)[0]

    def _write_i64(self, offset: int, value: int) -> None:
        struct.pack_into("<q", self._mm, offset, int(value))

    def _slot_offset(self, worker_idx: int) -> int:
        return _HEADER_BYTES + worker_idx * _SLOT_STRIDE

    def _tier_stat_offset(self, tier_idx: int) -> int:
        return _OFF_TIER_STATS_BASE + tier_idx * 32

    def _sum_worker_slots(self) -> tuple[int, int, int, int, int]:
        n_active = 0
        n_reg = 0
        backlog = 0
        ready = 0
        inflight = 0
        for idx in range(self.num_workers):
            a, r, b, rd, inf = _SLOT_STRUCT.unpack_from(self._mm, self._slot_offset(idx))
            n_active += a
            n_reg += r
            backlog += b
            ready += rd
            inflight += inf
        return n_active, n_reg, backlog, ready, inflight

    def _compute_tier_for_counts(
        self, n_active: int, completion_seen: bool, peak_registered: int
    ) -> tuple[int, DynamicBudgetTier, float]:
        denom = max(self.batch_size, peak_registered, 1)
        if n_active > 0 and not completion_seen:
            r = 1.0
        else:
            r = min(1.0, max(0.0, n_active / float(denom)))
        tier_idx = len(self.tiers) - 1
        for idx, tier in enumerate(self.tiers):
            if r >= tier.r_min:
                tier_idx = idx
                break
        return tier_idx, self.tiers[tier_idx], r

    def _effective_controls(
        self, tier_idx: int, tier: DynamicBudgetTier, r: float, n_active: int, backlog: int
    ) -> tuple[int, float, int, int, int, bool]:
        """Return (m_max, d_eff, h_eff, m_min_eff, b_safe, safety_triggered)."""
        m_max = tier.m_max if self.dynamic_engine_m else (self.fixed_m or tier.m_max)
        h_eff = tier.h
        if tier_idx == len(self.tiers) - 1 and r < self.tail_low_h_r:
            h_eff = min(h_eff, FOLLOW_KV_BLOCK_SIZE)
        m_min_eff = tier.m_min
        d_eff = tier.d_max
        if self.b_safe_max > 0:
            floor = min(self.b_safe_floor, self.b_safe_max)
            b_safe = round(floor + (self.b_safe_max - floor) * r)
        else:
            b_safe = 0
        safety_triggered = bool(self.b_safe_max > 0 and n_active > 0 and backlog > b_safe and d_eff < 1.0)
        if safety_triggered:
            over = min(1.0, (backlog - b_safe) / max(1024.0, 0.15 * max(1, b_safe)))
            d_eff = min(1.0, d_eff + (1.0 - d_eff) * max(0.65, over))
            if over >= 0.85:
                d_eff = 1.0
            m_min_eff = 0
            h_eff = min(h_eff, 64)
        return m_max, d_eff, h_eff, m_min_eff, b_safe, safety_triggered

    def _sync_local_slot(self) -> tuple[int, int, int, int, int]:
        """Recompute this worker's slot directly from ``self._local_seqs`` (leak-free)."""
        # Read current global h so ready_tokens reflects currently eligible mid hops
        g_active, _, g_backlog, _, _ = self._sum_worker_slots()
        comp_seen = bool(self._read_i64(_OFF_COMPLETION_SEEN))
        peak_reg = self._read_i64(_OFF_PEAK_REGISTERED)
        t_idx, tier, r = self._compute_tier_for_counts(g_active, comp_seen, peak_reg)
        _, _, h_cur, _, _, _ = self._effective_controls(t_idx, tier, r, g_active, g_backlog)

        local_active = 0
        local_reg = len(self._local_seqs)
        local_backlog = 0
        local_ready = 0
        local_inflight = 0
        saw_done = False

        for entry in self._local_seqs.values():
            seq_len = len(entry.state.prompt_ids) + len(entry.state.response_ids)
            done = bool(entry.state.student_done)
            if done:
                saw_done = True
            else:
                local_active += 1
            unscored = max(0, seq_len - entry.scored_seq_len)
            local_backlog += unscored
            if entry.in_flight_mid:
                local_inflight += max(0, entry.inflight_mid_tokens)
            elif not done:
                sub_len = follow_submit_len(seq_len, False, entry.scored_seq_len, min_hop=h_cur)
                if sub_len > entry.scored_seq_len:
                    local_ready += sub_len - entry.scored_seq_len

        _SLOT_STRUCT.pack_into(
            self._mm,
            self._slot_offset(self.worker_idx),
            local_active,
            local_reg,
            local_backlog,
            local_ready,
            local_inflight,
        )
        if saw_done and not comp_seen:
            with self._header_lock():
                self._write_i64(_OFF_COMPLETION_SEEN, 1)
                self._refresh_header_locked(self._clock_ns())
        return local_active, local_reg, local_backlog, local_ready, local_inflight

    def _refresh_header_locked(self, now_ns: int) -> dict[str, Any]:
        n_active, n_reg, backlog, ready, inflight = self._sum_worker_slots()
        had_work = bool(self._read_i64(_OFF_STEP_HAD_WORK))
        if n_reg > 0 and not had_work:
            # Anchor generation-window dwell time at the first sequence registration of this step
            self._write_i64(_OFF_STEP_HAD_WORK, 1)
            self._write_i64(_OFF_TIER_ENTER_NS, now_ns)
            had_work = True
        peak_reg = max(self._read_i64(_OFF_PEAK_REGISTERED), n_reg)
        self._write_i64(_OFF_PEAK_REGISTERED, peak_reg)
        peak_bl = max(self._read_i64(_OFF_PEAK_BACKLOG), backlog)
        self._write_i64(_OFF_PEAK_BACKLOG, peak_bl)

        comp_seen = bool(self._read_i64(_OFF_COMPLETION_SEEN))
        computed_tier_idx, _, r = self._compute_tier_for_counts(n_active, comp_seen, peak_reg)
        old_tier_idx = self._read_i64(_OFF_ACTIVE_TIER)
        # Within an active step, N_active decays monotonically: keep tier transitions monotonic (0 -> 1 -> 2)
        new_tier_idx = max(old_tier_idx, computed_tier_idx) if had_work else computed_tier_idx
        tier = self.tiers[new_tier_idx]
        enter_ns = self._read_i64(_OFF_TIER_ENTER_NS) or now_ns
        if new_tier_idx != old_tier_idx:
            elapsed = max(0, now_ns - enter_ns)
            off_old = self._tier_stat_offset(old_tier_idx)
            dwell, disp, toks, done_d = _TIER_STAT_STRUCT.unpack_from(self._mm, off_old)
            _TIER_STAT_STRUCT.pack_into(self._mm, off_old, dwell + elapsed, disp, toks, done_d)
            self._write_i64(_OFF_ACTIVE_TIER, new_tier_idx)
            self._write_i64(_OFF_TIER_ENTER_NS, now_ns)
            if had_work:
                self._write_i64(_OFF_TIER_SWITCHES, self._read_i64(_OFF_TIER_SWITCHES) + 1)

        m_max, d_eff, h_eff, m_min_eff, b_safe, safety_now = self._effective_controls(
            new_tier_idx, tier, r, n_active, backlog
        )
        was_safety = bool(self._read_i64(_OFF_SAFETY_ACTIVE))
        if safety_now and not was_safety:
            self._write_i64(_OFF_SAFETY_TRIGGERS, self._read_i64(_OFF_SAFETY_TRIGGERS) + 1)
        self._write_i64(_OFF_SAFETY_ACTIVE, 1 if safety_now else 0)

        if self.dynamic_engine_m and self.state_file:
            pub_m = self._read_i64(_OFF_PUBLISHED_M_MAX)
            if pub_m != m_max:
                write_dyn_budget_state(self.state_file, m_max)
                self._write_i64(_OFF_PUBLISHED_M_MAX, m_max)

        # If effective duty increased (tier drop or safety boost), cap stale cooldown immediately
        next_burst_ns = self._read_i64(_OFF_NEXT_BURST_NS)
        if d_eff >= 1.0 and next_burst_ns > now_ns:
            self._write_i64(_OFF_NEXT_BURST_NS, now_ns)
            next_burst_ns = now_ns
        elif 0.0 < d_eff < 1.0 and next_burst_ns > now_ns:
            max_wait_ns = round((tier.tau_s / d_eff) * 1e9)
            if next_burst_ns - now_ns > max_wait_ns:
                next_burst_ns = now_ns + max_wait_ns
                self._write_i64(_OFF_NEXT_BURST_NS, next_burst_ns)

        return {
            "n_active": n_active,
            "n_registered": n_reg,
            "backlog_tokens": backlog,
            "ready_tokens": ready,
            "inflight_mid_tokens": inflight,
            "r": r,
            "tier_idx": new_tier_idx,
            "tier": tier,
            "m_max": m_max,
            "d_max": tier.d_max,
            "d_eff": d_eff,
            "h_eff": h_eff,
            "m_min_eff": m_min_eff,
            "b_safe": b_safe,
            "safety_triggered": safety_now,
            "tau_s": tier.tau_s,
            "burst_tokens_used": self._read_i64(_OFF_BURST_USED),
            "next_burst_ns": next_burst_ns,
        }

    def _read_snapshot_fast(self) -> dict[str, Any]:
        """Lock-free read of global mmap state for fast admission eligibility checks."""
        n_active, n_reg, backlog, ready, inflight = self._sum_worker_slots()
        comp_seen = bool(self._read_i64(_OFF_COMPLETION_SEEN))
        peak_reg = max(self._read_i64(_OFF_PEAK_REGISTERED), n_reg)
        had_work = bool(self._read_i64(_OFF_STEP_HAD_WORK))
        old_tier_idx = max(0, min(len(self.tiers) - 1, self._read_i64(_OFF_ACTIVE_TIER)))
        computed_tier_idx, _, r = self._compute_tier_for_counts(n_active, comp_seen, peak_reg)
        tier_idx = max(old_tier_idx, computed_tier_idx) if had_work else computed_tier_idx
        tier = self.tiers[tier_idx]
        m_max, d_eff, h_eff, m_min_eff, b_safe, safety_now = self._effective_controls(
            tier_idx, tier, r, n_active, backlog
        )
        was_safety = bool(self._read_i64(_OFF_SAFETY_ACTIVE))
        needs_header_sync = (tier_idx != old_tier_idx) or (safety_now != was_safety)
        return {
            "n_active": n_active,
            "n_registered": n_reg,
            "backlog_tokens": backlog,
            "ready_tokens": ready,
            "inflight_mid_tokens": inflight,
            "r": r,
            "tier_idx": tier_idx,
            "m_max": m_max,
            "d_eff": d_eff,
            "h_eff": h_eff,
            "m_min_eff": m_min_eff,
            "b_safe": b_safe,
            "safety_triggered": safety_now,
            "burst_tokens_used": self._read_i64(_OFF_BURST_USED),
            "needs_header_sync": needs_header_sync,
        }

    def snapshot_global_state(self) -> dict[str, Any]:
        self._sync_local_slot()
        with self._header_lock():
            return self._refresh_header_locked(self._clock_ns())

    def register_sequence(self, seq_id: str, state: StudentTokenState) -> None:
        prev_cb = getattr(state, "_on_change", None)
        entry = _LocalSeqEntry(
            seq_id=seq_id,
            state=state,
            scored_seq_len=0,
            in_flight_mid=False,
            last_synced_resp_len=len(state.response_ids),
            last_synced_done=bool(state.student_done),
            prev_on_change=prev_cb,
        )

        def _on_state_change() -> None:
            if prev_cb is not None:
                prev_cb()
            done = bool(state.student_done)
            resp_len = len(state.response_ids)
            if done != entry.last_synced_done or abs(resp_len - entry.last_synced_resp_len) >= _SYNC_RESP_STRIDE:
                entry.last_synced_done = done
                entry.last_synced_resp_len = resp_len
                self._sync_local_slot()

        state._on_change = _on_state_change
        self._local_seqs[seq_id] = entry
        self._sync_local_slot()
        with self._header_lock():
            self._refresh_header_locked(self._clock_ns())

    def update_scored_len(self, seq_id: str, scored_seq_len: int) -> None:
        entry = self._local_seqs.get(seq_id)
        if entry is not None:
            entry.scored_seq_len = max(entry.scored_seq_len, int(scored_seq_len))
            entry.last_synced_resp_len = len(entry.state.response_ids)
            entry.last_synced_done = bool(entry.state.student_done)
            self._sync_local_slot()
            with self._header_lock():
                self._refresh_header_locked(self._clock_ns())

    def set_in_flight_mid(self, seq_id: str, in_flight: bool, tokens: int = 0) -> None:
        entry = self._local_seqs.get(seq_id)
        if entry is not None:
            entry.in_flight_mid = bool(in_flight)
            entry.inflight_mid_tokens = max(0, int(tokens)) if in_flight else 0
            self._sync_local_slot()

    def record_done_dispatch(self, new_tokens: int) -> None:
        """Record an immediate priority-0 student_done dispatch and charge its GPU work to the mid-follow duty window."""
        tok = max(0, int(new_tokens))
        now_ns = self._clock_ns()
        with self._header_lock():
            self._write_i64(_OFF_COMPLETION_SEEN, 1)
            snap = self._refresh_header_locked(now_ns)
            off = self._tier_stat_offset(snap["tier_idx"])
            dwell, disp, toks, done_d = _TIER_STAT_STRUCT.unpack_from(self._mm, off)
            _TIER_STAT_STRUCT.pack_into(self._mm, off, dwell, disp, toks, done_d + 1)
            self._write_i64(_OFF_DONE_TOKENS, self._read_i64(_OFF_DONE_TOKENS) + tok)

            d_eff = snap["d_eff"]
            if self.charge_done_tokens and tok > 0 and 0.0 < d_eff < 1.0:
                # Priority-0 student_done requests run unchunked up to _max_tier_m on the engine
                m_exec = max(1, self._max_tier_m)
                tau_exec_s = self._max_tier_tau_s
                burst_start_ns = self._read_i64(_OFF_BURST_START_NS)
                burst_used = self._read_i64(_OFF_BURST_USED)
                next_burst_ns = self._read_i64(_OFF_NEXT_BURST_NS)
                max_horizon_ns = now_ns + round(_MAX_DONE_COOLDOWN_HORIZON_S * 1e9)

                if burst_used > 0 and (now_ns - burst_start_ns) >= self.burst_window_ns:
                    cycle_ns = round((snap["tau_s"] * (burst_used / float(max(1, snap["m_max"]))) / d_eff) * 1e9)
                    next_burst_ns = max(next_burst_ns, burst_start_ns + cycle_ns)
                    burst_used = 0
                    self._write_i64(_OFF_BURST_USED, 0)

                if now_ns < next_burst_ns:
                    add_ns = round((tau_exec_s * (tok / float(m_exec)) / d_eff) * 1e9)
                    self._write_i64(_OFF_NEXT_BURST_NS, min(max_horizon_ns, next_burst_ns + add_ns))
                else:
                    if burst_used == 0:
                        burst_start_ns = now_ns
                        self._write_i64(_OFF_BURST_START_NS, burst_start_ns)
                    total_used = burst_used + tok
                    if total_used >= snap["m_max"]:
                        cycle_ns = round((tau_exec_s * (total_used / float(m_exec)) / d_eff) * 1e9)
                        self._write_i64(_OFF_NEXT_BURST_NS, min(max_horizon_ns, burst_start_ns + cycle_ns))
                        self._write_i64(_OFF_BURST_USED, 0)
                    else:
                        self._write_i64(_OFF_BURST_USED, total_used)

    def unregister_sequence(self, seq_id: str) -> Optional[dict[str, Any]]:
        self._waiting_ready_tokens.pop(seq_id, None)
        entry = self._local_seqs.pop(seq_id, None)
        if entry is not None:
            entry.state._on_change = entry.prev_on_change
        self._sync_local_slot()
        now_ns = self._clock_ns()
        with self._header_lock():
            if entry is not None:
                self._write_i64(_OFF_COMPLETION_SEEN, 1)
            snap = self._refresh_header_locked(now_ns)
            if snap["n_registered"] == 0 and self._read_i64(_OFF_STEP_HAD_WORK) == 1:
                return self._flush_and_reset_step_locked(now_ns)
        return None

    def _flush_and_reset_step_locked(self, now_ns: int) -> dict[str, Any]:
        cur_tier = self._read_i64(_OFF_ACTIVE_TIER)
        enter_ns = self._read_i64(_OFF_TIER_ENTER_NS) or now_ns
        off_cur = self._tier_stat_offset(cur_tier)
        dwell, disp, toks, done_d = _TIER_STAT_STRUCT.unpack_from(self._mm, off_cur)
        _TIER_STAT_STRUCT.pack_into(self._mm, off_cur, dwell + max(0, now_ns - enter_ns), disp, toks, done_d)

        step_idx = self._read_i64(_OFF_STEP_IDX) + 1
        self._write_i64(_OFF_STEP_IDX, step_idx)

        tier_stats = []
        total_mid_disp = 0
        total_mid_toks = 0
        total_done_disp = 0
        for idx, t in enumerate(self.tiers):
            dw, dp, tk, dd = _TIER_STAT_STRUCT.unpack_from(self._mm, self._tier_stat_offset(idx))
            total_mid_disp += dp
            total_mid_toks += tk
            total_done_disp += dd
            tier_stats.append(
                {
                    "tier": idx,
                    "r_min": t.r_min,
                    "m_max": t.m_max if self.dynamic_engine_m else (self.fixed_m or t.m_max),
                    "d_max": t.d_max,
                    "h": t.h,
                    "m_min": t.m_min,
                    "dwell_s": round(dw / 1e9, 4),
                    "mid_dispatches": dp,
                    "mid_tokens": tk,
                    "done_dispatches": dd,
                }
            )

        record = {
            "step_idx": step_idx,
            "ts": time.time(),
            "peak_registered": self._read_i64(_OFF_PEAK_REGISTERED),
            "peak_backlog_tokens": self._read_i64(_OFF_PEAK_BACKLOG),
            "safety_triggers": self._read_i64(_OFF_SAFETY_TRIGGERS),
            "safety_dispatches": self._read_i64(_OFF_SAFETY_DISPATCHES),
            "tier_switches": self._read_i64(_OFF_TIER_SWITCHES),
            "mid_dispatches_total": total_mid_disp,
            "mid_tokens_total": total_mid_toks,
            "done_dispatches_total": total_done_disp,
            "done_tokens_total": self._read_i64(_OFF_DONE_TOKENS),
            "dynamic_engine_m": self.dynamic_engine_m,
            "b_safe_max": self.b_safe_max,
            "tiers": tier_stats,
        }

        if self.trace_dir:
            os.makedirs(self.trace_dir, exist_ok=True)
            path = os.path.join(self.trace_dir, "dyn_budget_stats.jsonl")
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        # Reset per-step counters and return engine state file to Tier 0 M_max for the next step
        self._write_i64(_OFF_COMPLETION_SEEN, 0)
        self._write_i64(_OFF_PEAK_REGISTERED, 0)
        self._write_i64(_OFF_BURST_START_NS, 0)
        self._write_i64(_OFF_BURST_USED, 0)
        self._write_i64(_OFF_NEXT_BURST_NS, 0)
        self._write_i64(_OFF_PEAK_BACKLOG, 0)
        self._write_i64(_OFF_SAFETY_TRIGGERS, 0)
        self._write_i64(_OFF_ACTIVE_TIER, 0)
        self._write_i64(_OFF_TIER_ENTER_NS, now_ns)
        self._write_i64(_OFF_STEP_HAD_WORK, 0)
        self._write_i64(_OFF_SAFETY_ACTIVE, 0)
        self._write_i64(_OFF_TIER_SWITCHES, 0)
        self._write_i64(_OFF_SAFETY_DISPATCHES, 0)
        self._write_i64(_OFF_DONE_TOKENS, 0)
        for idx in range(len(self.tiers)):
            _TIER_STAT_STRUCT.pack_into(self._mm, self._tier_stat_offset(idx), 0, 0, 0, 0)
        if self.dynamic_engine_m and self.state_file:
            init_m = self.tiers[0].m_max
            if self._read_i64(_OFF_PUBLISHED_M_MAX) != init_m:
                write_dyn_budget_state(self.state_file, init_m)
                self._write_i64(_OFF_PUBLISHED_M_MAX, init_m)

        return record

    def try_claim_mid_dispatch(self, new_tokens: int) -> tuple[bool, float]:
        """Atomically try to admit ``new_tokens`` under current tier's ``(M_max, d_eff, tau_s)``."""
        now_ns = self._clock_ns()
        with self._header_lock():
            snap = self._refresh_header_locked(now_ns)
            tier_idx = snap["tier_idx"]
            m_max = snap["m_max"]
            d_eff = snap["d_eff"]
            tau_s = snap["tau_s"]

            # Keep PP8 pipeline saturated (inflight_window * M_max) without flooding vLLM's internal
            # waiting queue with stale mid-follow hops that finished sequences would overtake.
            if self.inflight_window > 0 and snap["inflight_mid_tokens"] >= self.inflight_window * m_max:
                return False, 0.004

            if d_eff >= 1.0:
                self._write_i64(_OFF_BURST_USED, 0)
                self._write_i64(_OFF_NEXT_BURST_NS, 0)
                self._record_mid_admitted_locked(tier_idx, new_tokens, snap["safety_triggered"])
                return True, 0.0

            burst_start_ns = self._read_i64(_OFF_BURST_START_NS)
            burst_used = self._read_i64(_OFF_BURST_USED)
            next_burst_ns = self._read_i64(_OFF_NEXT_BURST_NS)

            # Close stale partial burst before evaluating cooldown
            if burst_used > 0 and (now_ns - burst_start_ns) >= self.burst_window_ns:
                cycle_ns = round((tau_s * (burst_used / float(max(1, m_max))) / d_eff) * 1e9)
                next_burst_ns = max(next_burst_ns, burst_start_ns + cycle_ns)
                burst_used = 0
                self._write_i64(_OFF_BURST_USED, 0)
                self._write_i64(_OFF_NEXT_BURST_NS, next_burst_ns)

            if now_ns < next_burst_ns:
                return False, max(0.001, (next_burst_ns - now_ns) / 1e9)

            if burst_used == 0:
                burst_start_ns = now_ns
                self._write_i64(_OFF_BURST_START_NS, burst_start_ns)

            burst_used += int(new_tokens)
            if burst_used >= m_max:
                cycle_ns = round((tau_s * (burst_used / float(max(1, m_max))) / d_eff) * 1e9)
                self._write_i64(_OFF_NEXT_BURST_NS, burst_start_ns + cycle_ns)
                self._write_i64(_OFF_BURST_USED, 0)
            else:
                self._write_i64(_OFF_BURST_USED, burst_used)

            self._record_mid_admitted_locked(tier_idx, new_tokens, snap["safety_triggered"])
            return True, 0.0

    def _record_mid_admitted_locked(self, tier_idx: int, new_tokens: int, safety_triggered: bool) -> None:
        off = self._tier_stat_offset(tier_idx)
        dwell, disp, toks, done_d = _TIER_STAT_STRUCT.unpack_from(self._mm, off)
        _TIER_STAT_STRUCT.pack_into(self._mm, off, dwell, disp + 1, toks + int(new_tokens), done_d)
        if safety_triggered:
            self._write_i64(_OFF_SAFETY_DISPATCHES, self._read_i64(_OFF_SAFETY_DISPATCHES) + 1)

    async def _wait_state_or_timeout(self, state: StudentTokenState, timeout_s: float) -> None:
        state.event.clear()
        if state.student_done:
            return
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(state.event.wait(), timeout=max(0.001, timeout_s))

    async def wait_and_admit(
        self,
        seq_id: str,
        state: StudentTokenState,
        scored_seq_len: int,
    ) -> tuple[int, bool]:
        """Wait until ``seq_id`` can dispatch either a final request or an admitted mid-follow hop.

        Returns ``(submit_len, is_done_dispatch)``. ``submit_len == 0`` means ``student_done``
        with no remaining unscored tokens.
        """
        coalesce_since: Optional[float] = None
        yielded_for_larger = False
        try:
            while True:
                seq_len = len(state.prompt_ids) + len(state.response_ids)
                if state.student_done:
                    self._sync_local_slot()
                    sub = follow_submit_len(seq_len, True, scored_seq_len)
                    if sub > scored_seq_len:
                        self.record_done_dispatch(sub - scored_seq_len)
                    return sub, True

                # Fast O(1) check: mid-follow never dispatches with fewer than 1 full KV block + 1 token
                if seq_len - scored_seq_len < FOLLOW_KV_BLOCK_SIZE:
                    self._waiting_ready_tokens.pop(seq_id, None)
                    coalesce_since = None
                    yielded_for_larger = False
                    state.event.clear()
                    if not state.student_done and (len(state.prompt_ids) + len(state.response_ids) - scored_seq_len) < FOLLOW_KV_BLOCK_SIZE:
                        await state.event.wait()
                    continue

                snap = self._read_snapshot_fast()
                if snap["needs_header_sync"]:
                    snap = self.snapshot_global_state()
                h_eff = snap["h_eff"]
                m_min_eff = snap["m_min_eff"]
                m_max = snap["m_max"]

                submit_len = follow_submit_len(seq_len, False, scored_seq_len, min_hop=h_eff)
                new_tokens = submit_len - scored_seq_len
                if new_tokens <= 0:
                    self._waiting_ready_tokens.pop(seq_id, None)
                    coalesce_since = None
                    yielded_for_larger = False
                    if h_eff <= FOLLOW_KV_BLOCK_SIZE:
                        state.event.clear()
                        if not state.student_done and follow_submit_len(
                            len(state.prompt_ids) + len(state.response_ids), False, scored_seq_len, min_hop=h_eff
                        ) <= scored_seq_len:
                            await state.event.wait()
                    else:
                        await self._wait_state_or_timeout(state, timeout_s=0.035)
                    continue

                # Sequence is eligible (>= h_eff): publish exact ready_tokens to this worker's mmap slot
                entry = self._local_seqs.get(seq_id)
                if entry is not None and entry.last_synced_resp_len != len(state.response_ids):
                    entry.last_synced_resp_len = len(state.response_ids)
                    self._sync_local_slot()
                    snap = self._read_snapshot_fast()

                self._waiting_ready_tokens[seq_id] = new_tokens
                now_s = self._clock_ns() / 1e9
                if coalesce_since is None:
                    coalesce_since = now_s
                pool_ready = (
                    m_min_eff <= 0
                    or (snap["ready_tokens"] + snap["burst_tokens_used"]) >= m_min_eff
                    or (now_s - coalesce_since) >= self.max_coalesce_wait_s
                    or snap["n_active"] <= 2
                )
                if not pool_ready:
                    await self._wait_state_or_timeout(state, timeout_s=0.008)
                    continue

                # Prefer larger ready hops on the same worker first when filling an M_max burst
                if not yielded_for_larger and len(self._waiting_ready_tokens) > 1:
                    larger_tokens = sum(
                        tok for other_id, tok in self._waiting_ready_tokens.items() if other_id != seq_id and tok > new_tokens
                    )
                    if larger_tokens >= m_max:
                        yielded_for_larger = True
                        await asyncio.sleep(0)
                        continue
                yielded_for_larger = False

                admitted, wait_s = self.try_claim_mid_dispatch(new_tokens)
                if admitted:
                    return submit_len, False

                await self._wait_state_or_timeout(state, timeout_s=min(0.020, max(0.001, wait_s)))
        finally:
            self._waiting_ready_tokens.pop(seq_id, None)
