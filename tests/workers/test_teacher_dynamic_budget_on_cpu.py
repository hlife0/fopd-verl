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
"""CPU unit tests for zero-RPC N_active-aware Teacher dynamic budget scheduling."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.workers.test_teacher_follow_on_cpu import (
    _assert_matches_oneshot,
    _CachingTeacher,
    _follow_manager,
    _oneshot_rows,
    _settle,
    teacher_topk_equivalent,
)
from verl.experimental.teacher_loop.teacher_dynamic_budget import (
    DynamicTeacherPacer,
    get_dyn_budget_config_from_env,
    init_dyn_mmap_file,
    parse_dyn_tiers,
    write_dyn_budget_state,
)
from verl.experimental.teacher_loop.teacher_follow import FOLLOW_KV_BLOCK_SIZE, StudentTokenState
from verl.experimental.teacher_loop.teacher_model import _configure_teacher_follow_replicas


def test_default_env_leaves_dynamic_budget_off(monkeypatch):
    monkeypatch.delenv("FOPD_DYN_BUDGET", raising=False)
    assert get_dyn_budget_config_from_env() is None


def test_multi_worker_mmap_aggregation_and_tier_transitions(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "dyn.bin"))
    state_path = str(tmp_path / "m_max.txt")
    trace_dir = tmp_path / "trace"
    now = [1_000_000_000]

    def clock_ns():
        return now[0]

    tiers = [
        [0.625, 1024, 0.30, 512, 1024, 35.0],
        [0.250, 1280, 0.65, 256, 960, 43.0],
        [0.000, 2048, 1.00, 128, 0, 55.0],
    ]
    pacers = [
        DynamicTeacherPacer(
            tiers,
            mmap_file=mmap_path,
            state_file=state_path,
            worker_idx=w,
            num_workers=4,
            batch_size=12,
            b_safe_max=90000,
            dynamic_engine_m=True,
            trace_dir=str(trace_dir),
            clock_ns=clock_ns,
        )
        for w in range(4)
    ]

    async def run():
        states: list[tuple[int, str, StudentTokenState]] = []
        # Register 12 sequences one by one across 4 workers: batch admission stays in Tier 0
        for idx in range(12):
            w = idx % 4
            sid = f"seq-{idx}"
            st = StudentTokenState()
            st.set_prompt(list(range(32)))
            pacers[w].register_sequence(sid, st)
            snap = pacers[w].snapshot_global_state()
            assert snap["tier_idx"] == 0
            assert snap["m_max"] == 1024
            states.append((w, sid, st))

        assert Path(state_path).read_text(encoding="utf-8").strip() == "1024"
        snap0 = pacers[0].snapshot_global_state()
        assert snap0["n_active"] == 12
        assert snap0["backlog_tokens"] == 12 * 32

        # Advance 2.0 s in Tier 0 and finish 5 sequences -> N_active = 7 (r = 7/12 = 0.583 < 0.625 -> Tier 1)
        now[0] += 2_000_000_000
        for w, sid, st in states[:5]:
            st.mark_done()
            pacers[w].update_scored_len(sid, 32)
        snap1 = pacers[1].snapshot_global_state()
        assert snap1["n_active"] == 7
        assert snap1["tier_idx"] == 1
        assert (snap1["m_max"], snap1["d_max"], snap1["h_eff"], snap1["m_min_eff"]) == (1280, 0.65, 256, 960)
        assert Path(state_path).read_text(encoding="utf-8").strip() == "1280"

        # Advance 1.5 s in Tier 1 and finish 5 more sequences -> N_active = 2 (r = 2/12 = 0.167 < 0.25 -> Tier 2)
        now[0] += 1_500_000_000
        for w, sid, st in states[5:10]:
            st.mark_done()
            pacers[w].update_scored_len(sid, 32)
        snap2 = pacers[2].snapshot_global_state()
        assert snap2["n_active"] == 2
        assert snap2["tier_idx"] == 2
        assert (snap2["m_max"], snap2["d_max"], snap2["h_eff"], snap2["m_min_eff"]) == (2048, 1.00, 128, 0)
        assert Path(state_path).read_text(encoding="utf-8").strip() == "2048"

        # Finish 11th sequence -> N_active = 1 (r = 1/12 = 0.083 < 0.10 -> tail low-h drops to 16)
        now[0] += 1_000_000_000
        w10, _, st10 = states[10]
        st10.mark_done()
        snap_tail = pacers[w10].snapshot_global_state()
        assert snap_tail["n_active"] == 1
        assert snap_tail["h_eff"] == FOLLOW_KV_BLOCK_SIZE

        # Unregister all sequences -> flushes 1 step record and resets state_file to Tier 0 (1024)
        now[0] += 500_000_000
        for w, sid, st in states:
            st.mark_done()
            pacers[w].unregister_sequence(sid)

        stats_file = trace_dir / "dyn_budget_stats.jsonl"
        assert stats_file.exists()
        rows = [json.loads(line) for line in stats_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
        assert rows[0]["tier_switches"] == 2
        assert rows[0]["tiers"][0]["dwell_s"] == pytest.approx(2.0, abs=0.01)
        assert rows[0]["tiers"][1]["dwell_s"] == pytest.approx(1.5, abs=0.01)
        assert rows[0]["tiers"][2]["dwell_s"] == pytest.approx(1.5, abs=0.01)
        assert Path(state_path).read_text(encoding="utf-8").strip() == "1024"

    try:
        asyncio.run(run())
    finally:
        for p in pacers:
            p.close()


def test_duty_cycle_pacing_interval_and_m_min_coalescing(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "pace.bin"))
    now = [10_000_000_000]

    # Single active tier: M_max=1024, d_max=0.40, h=512, M_min=1024, tau_ms=40 -> full burst cycle = 100 ms
    tiers = [[0.0, 1024, 0.40, 512, 1024, 40.0]]
    p0 = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=2,
        batch_size=4,
        b_safe_max=500000,
        clock_ns=lambda: now[0],
    )
    p1 = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=1,
        num_workers=2,
        batch_size=4,
        b_safe_max=500000,
        clock_ns=lambda: now[0],
    )

    async def run():
        s0, s1, s2, s3 = (StudentTokenState() for _ in range(4))
        for s in (s0, s1, s2, s3):
            s.set_prompt(list(range(32)))
        p0.register_sequence("s0", s0)
        p0.register_sequence("s2", s2)
        p1.register_sequence("s1", s1)
        p1.register_sequence("s3", s3)

        # Only s0 reaches 513 aligned tokens (< M_min=1024): ready_tokens == 513 < 1024
        s0.update_response(list(range(485)))  # total 517 -> aligned 32*16 + 1 = 513 >= h=512
        snap = p0.snapshot_global_state()
        assert snap["ready_tokens"] == 513
        waiter = asyncio.create_task(p0.wait_and_admit("s0", s0, 0))
        await asyncio.sleep(0.02)
        assert not waiter.done()

        # s1 on worker 1 also reaches 513 aligned tokens -> ReadyPool = 1026 >= M_min=1024!
        s1.update_response(list(range(485)))
        sub0, done0 = await asyncio.wait_for(waiter, timeout=0.5)
        sub1, done1 = await asyncio.wait_for(p1.wait_and_admit("s1", s1, 0), timeout=0.5)
        assert (sub0, done0) == (513, False)
        assert (sub1, done1) == (513, False)

        # Burst of 1026 tokens (>= 1024) closed: cycle = 40ms * (1026/1024) / 0.40 = 100.08 ms
        now[0] += 25_000_000  # +25 ms: still ~75 ms left in cooldown
        ok, wait_s = p0.try_claim_mid_dispatch(513)
        assert not ok
        assert 0.070 <= wait_s <= 0.080

        now[0] += 76_000_000  # +101 ms total: cooldown elapsed, next burst admitted immediately
        ok2, wait_s2 = p0.try_claim_mid_dispatch(513)
        assert ok2 and wait_s2 == 0.0

        for p, sid in ((p0, "s0"), (p0, "s2"), (p1, "s1"), (p1, "s3")):
            p.unregister_sequence(sid)

    try:
        asyncio.run(run())
    finally:
        p0.close()
        p1.close()


def test_backlog_safety_line_boosts_duty_and_recovers(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "safety.bin"))
    now = [5_000_000_000]
    tiers = [[0.0, 1024, 0.25, 512, 1024, 40.0]]
    pacer = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=1,
        batch_size=4,
        b_safe_max=5000,
        b_safe_floor=1000,
        clock_ns=lambda: now[0],
    )

    async def run():
        states = [StudentTokenState() for _ in range(4)]
        for i, st in enumerate(states):
            st.set_prompt(list(range(64)))
            pacer.register_sequence(f"s{i}", st)

        # Consume one 1024-token burst to enter a 160 ms cooldown (40 ms / 0.25 = 160 ms)
        ok, _ = pacer.try_claim_mid_dispatch(1024)
        assert ok
        now[0] += 10_000_000
        ok_cool, wait_s = pacer.try_claim_mid_dispatch(512)
        assert not ok_cool and wait_s > 0.14

        # Push global backlog above B_safe (5000): 4 * 1600 = 6400 > 5000
        for st in states:
            st.update_response(list(range(1536)))
        snap_hot = pacer.snapshot_global_state()
        assert snap_hot["backlog_tokens"] == 6400
        assert snap_hot["safety_triggered"] is True
        assert snap_hot["d_eff"] == pytest.approx(1.0)
        assert snap_hot["m_min_eff"] == 0

        # Cooldown is lifted immediately while safety line is active
        ok_boost, _ = pacer.try_claim_mid_dispatch(1024)
        assert ok_boost

        # Score backlog down below B_safe (4 * 400 = 1600 <= 5000) -> restores d_eff == 0.25
        for i in range(4):
            pacer.update_scored_len(f"s{i}", 1200)
        snap_cool = pacer.snapshot_global_state()
        assert snap_cool["backlog_tokens"] == 1600
        assert snap_cool["safety_triggered"] is False
        assert snap_cool["d_eff"] == pytest.approx(0.25)

        rec = None
        for i in range(4):
            rec = pacer.unregister_sequence(f"s{i}")
        assert rec is not None and rec["safety_triggers"] >= 1 and rec["safety_dispatches"] >= 1

    try:
        asyncio.run(run())
    finally:
        pacer.close()


def test_student_done_bypasses_h_m_min_and_duty_cooldown(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "done_bypass.bin"))
    # Strict mid-follow limits: h=512, M_min=2048, d_max=0.10, tau=100ms -> 1.0 s cooldown!
    tiers = [[0.0, 2048, 0.10, 512, 2048, 100.0]]
    pacer = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=1,
        batch_size=4,
        b_safe_max=500000,
    )
    teacher = _CachingTeacher(width=2)
    manager = _follow_manager(teacher, width=2, overtake=True)
    manager.dyn_pacer = pacer

    async def run():
        # Put pacer into a 1.0-second cooldown
        assert pacer.try_claim_mid_dispatch(2048)[0]
        assert not pacer.try_claim_mid_dispatch(512)[0]

        # Sequence s_short has only 25 tokens (<< h=512 and << M_min=2048), then finishes immediately
        s_short = StudentTokenState()
        s_short.set_prompt(list(range(10)))
        s_short.update_response(list(range(100, 115)))
        task = asyncio.create_task(manager.compute_teacher_logprobs_follow(s_short, request_id="short"))
        await _settle()
        assert teacher.calls == []  # Held back while still active
        s_short.mark_done()
        await _settle()
        # Immediate zero-blocking dispatch at priority=0 despite active 1.0s cooldown!
        assert teacher.calls == [("short", 25, 0)]
        teacher.release("short", 25)
        ids, lps, _ = await asyncio.wait_for(task, timeout=0.2)
        _assert_matches_oneshot(ids, lps, 25, 2)

    try:
        asyncio.run(run())
    finally:
        pacer.close()


@pytest.mark.parametrize("cancel_phase", ["wait_h", "wait_cooldown", "in_flight_hop"])
def test_cancellation_in_every_phase_leaves_zero_mmap_counts(tmp_path, cancel_phase):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "cancel.bin"))
    tiers = [[0.0, 1024, 0.20, 256, 1024, 80.0]]
    pacer = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=1,
        batch_size=4,
        b_safe_max=500000,
    )
    teacher = _CachingTeacher(width=2)
    manager = _follow_manager(teacher, width=2, overtake=True)
    manager.dyn_pacer = pacer

    async def run():
        st = StudentTokenState()
        if cancel_phase == "wait_h":
            st.set_prompt(list(range(32)))
        elif cancel_phase == "wait_cooldown":
            assert pacer.try_claim_mid_dispatch(1024)[0]
            st.set_prompt(list(range(32)))
            st.update_response(list(range(300)))
        else:
            pacer.max_coalesce_wait_s = 0.0
            st.set_prompt(list(range(32)))
            st.update_response(list(range(300)))

        task = asyncio.create_task(manager.compute_teacher_logprobs_follow(st, request_id="victim"))
        await asyncio.sleep(0.02)
        if cancel_phase == "in_flight_hop":
            assert len(teacher.calls) == 1
        assert pacer.snapshot_global_state()["n_active"] == 1
        assert pacer.snapshot_global_state()["backlog_tokens"] > 0

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=0.5)

        snap = pacer.snapshot_global_state()
        assert snap["n_active"] == 0
        assert snap["n_registered"] == 0
        assert snap["backlog_tokens"] == 0
        assert snap["ready_tokens"] == 0
        assert st._on_change is None

    try:
        asyncio.run(run())
    finally:
        pacer.close()


def test_end_to_end_prefix_cache_alignment_zero_hole_fills(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "e2e.bin"))
    state_path = str(tmp_path / "e2e_m.txt")
    trace_dir = tmp_path / "run_out"
    tiers = [
        [0.625, 512, 0.60, 128, 256, 5.0],
        [0.250, 1024, 0.80, 64, 128, 5.0],
        [0.000, 2048, 1.00, 32, 0, 5.0],
    ]
    pacers = [
        DynamicTeacherPacer(
            tiers,
            mmap_file=mmap_path,
            state_file=state_path,
            worker_idx=w,
            num_workers=2,
            batch_size=8,
            b_safe_max=8000,
            max_coalesce_wait_s=0.02,
            trace_dir=str(trace_dir),
        )
        for w in range(2)
    ]

    class AutoCachingTeacher:
        def __init__(self, width: int = 2, block: int = FOLLOW_KV_BLOCK_SIZE):
            self.width = width
            self.block = block
            self.cached: dict[str, set[tuple[int, ...]]] = {}

        async def generate(self, request_id, *, prompt_ids, sampling_params, priority=0, **kwargs):
            await asyncio.sleep(0.002)
            seq_cache = self.cached.setdefault(request_id, set())
            skip = sampling_params.get("skip_reading_prefix_cache", False)
            cached = 0
            if not skip:
                k = (len(prompt_ids) - 1) // self.block * self.block
                while k > 0 and tuple(prompt_ids[:k]) not in seq_cache:
                    k -= self.block
                cached = k
            n = len(prompt_ids)
            for k in range(self.block, n + 1, self.block):
                seq_cache.add(tuple(prompt_ids[:k]))
            ids, lps = _oneshot_rows(n + 1, self.width)
            return SimpleNamespace(
                extra_fields={
                    "prompt_ids": ids[cached : n - 1] + [[0] * self.width],
                    "prompt_logprobs": lps[cached : n - 1] + [[0.0] * self.width],
                    "num_cached_tokens": cached,
                    "decode_topk_ids": [7] * self.width,
                    "decode_topk_logprobs": [99.0] * self.width,
                }
            )

    teacher = AutoCachingTeacher(width=2)
    managers = [_follow_manager(teacher, width=2, overtake=True) for _ in range(2)]
    managers[0].dyn_pacer = pacers[0]
    managers[1].dyn_pacer = pacers[1]

    async def run():
        rng = random.Random(1234)
        states = []
        targets = []
        tasks = []
        for idx in range(8):
            p_len = rng.randint(24, 60)
            r_len = rng.randint(140, 360)
            st = StudentTokenState()
            st.set_prompt(list(range(idx * 1000, idx * 1000 + p_len)))
            states.append(st)
            targets.append(r_len)
            tasks.append(
                asyncio.create_task(
                    managers[idx % 2].compute_teacher_logprobs_follow(st, request_id=f"req-{idx}")
                )
            )

        # Stream response tokens at staggered rates so N_active decays 8 -> 0 across all 3 tiers
        cur = [0] * 8
        while any(cur[i] < targets[i] for i in range(8)):
            for i in range(8):
                if cur[i] < targets[i]:
                    cur[i] = min(targets[i], cur[i] + rng.randint(15, 45))
                    states[i].update_response(list(range(10000 + i * 1000, 10000 + i * 1000 + cur[i])))
                    if cur[i] >= targets[i] and not states[i].student_done:
                        states[i].mark_done()
            await asyncio.sleep(0.004)

        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
        for idx, (ids, lps, extra) in enumerate(results):
            total_len = len(states[idx].snapshot())
            want_ids, want_lps = _oneshot_rows(total_len, 2)
            ok, msg = teacher_topk_equivalent(
                ids, lps, torch.tensor(want_ids, dtype=torch.int32), torch.tensor(want_lps, dtype=torch.float32)
            )
            assert ok, msg
            req_rows = json.loads(extra["teacher_requests"])
            assert len(req_rows) >= 2
            assert all(r["hole_fills"] == 0 for r in req_rows)
            # Mid-follow payloads always satisfy 16k + 1 KV block alignment
            for r in req_rows:
                if not r["student_done"]:
                    assert (r["payload_len"] - 1) % FOLLOW_KV_BLOCK_SIZE == 0

        stats = [json.loads(l) for l in (trace_dir / "dyn_budget_stats.jsonl").read_text().splitlines() if l.strip()]
        assert len(stats) == 1
        assert stats[0]["tier_switches"] >= 2
        assert stats[0]["done_dispatches_total"] >= 1

    try:
        asyncio.run(run())
    finally:
        for p in pacers:
            p.close()


def test_vllm_dyn_budget_scheduler_updates_tokens_without_capping_running_reqs(monkeypatch, tmp_path):
    class BaseScheduler:
        def __init__(self):
            self.max_num_running_reqs = 96
            self.max_num_scheduled_tokens = 2048
            self.fail = False

        def schedule(self):
            self.observed = (self.max_num_running_reqs, self.max_num_scheduled_tokens)
            if self.fail:
                raise RuntimeError("boom")
            return self.observed

    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", SimpleNamespace(Scheduler=BaseScheduler))
    src = Path(__file__).parents[2] / "verl/experimental/teacher_loop/vllm_dyn_budget_scheduler.py"
    spec = importlib.util.spec_from_file_location("vllm_dyn_budget_scheduler_test", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    state_file = tmp_path / "dyn_m.txt"
    write_dyn_budget_state(str(state_file), 1024)
    monkeypatch.setenv("VERL_TEACHER_DYN_STATE_FILE", str(state_file))

    sched = mod.TeacherVllmDynamicBudgetScheduler()
    assert sched.schedule() == (96, 1024)
    assert (sched.max_num_running_reqs, sched.max_num_scheduled_tokens) == (96, 2048)

    write_dyn_budget_state(str(state_file), 1280)
    assert sched.schedule() == (96, 1280)

    write_dyn_budget_state(str(state_file), 2048)
    assert sched.schedule() == (96, 2048)

    write_dyn_budget_state(str(state_file), 768)
    sched.fail = True
    with pytest.raises(RuntimeError, match="boom"):
        sched.schedule()
    assert sched.observed == (96, 768)
    assert (sched.max_num_running_reqs, sched.max_num_scheduled_tokens) == (96, 2048)

    # Priority-0 urgent student_done prefill bypasses lower M_max (768) and gets full 2048 engine budget
    sched.fail = False
    sched.waiting = [SimpleNamespace(priority=1)]
    assert sched.schedule() == (96, 768)
    sched.waiting = [SimpleNamespace(priority=0)]
    assert sched.schedule() == (96, 2048)
    sched.waiting = []
    sched.running = [SimpleNamespace(priority=0, num_computed_tokens=1024, num_prompt_tokens=1800)]
    assert sched.schedule() == (96, 2048)
    sched.running = [SimpleNamespace(priority=0, num_computed_tokens=1800, num_prompt_tokens=1800)]
    assert sched.schedule() == (96, 768)


def test_configure_teacher_follow_replicas_dyn_full_and_dyn_pacer(monkeypatch, tmp_path):
    tiers = [[0.625, 1024, 0.30, 512, 1024, 35.0], [0.25, 1280, 0.65, 256, 960, 43.0], [0.0, 2048, 1.0, 128, 0, 55.0]]
    monkeypatch.setenv("FOPD_DYN_BUDGET", "1")
    monkeypatch.setenv("FOPD_DYN_TIERS", json.dumps(tiers))
    monkeypatch.setenv("VERL_TEACHER_DYN_MMAP_FILE", str(tmp_path / "m1.bin"))
    monkeypatch.setenv("VERL_TEACHER_DYN_STATE_FILE", str(tmp_path / "s1.txt"))
    monkeypatch.setenv("FOPD_DYN_ENGINE_M", "1")

    rep_full = SimpleNamespace(extra_env_vars={})
    rollout_full = SimpleNamespace(engine_kwargs={}, gpu_memory_utilization=0.9)
    distill = SimpleNamespace(
        teacher_follow_min_gpu_memory_utilization=0.75,
        teacher_follow_priority=True,
        teacher_follow_max_num_batched_tokens=2048,
        teacher_follow_async_scheduling=False,
    )
    _configure_teacher_follow_replicas([rep_full], rollout_full, distill)
    vllm_full = rollout_full.engine_kwargs["vllm"]
    assert vllm_full["scheduling_policy"] == "priority"
    assert vllm_full["max_num_batched_tokens"] == 2048
    assert vllm_full["scheduler_cls"].endswith("TeacherVllmDynamicBudgetScheduler")
    assert (tmp_path / "s1.txt").read_text(encoding="utf-8").strip() == "1024"
    assert rep_full.extra_env_vars["VERL_TEACHER_DYN_STATE_FILE"] == str(tmp_path / "s1.txt")

    # dyn_pacer mode: fixed M*=1280, no custom engine scheduler needed
    monkeypatch.setenv("FOPD_DYN_ENGINE_M", "0")
    monkeypatch.setenv("FOPD_DYN_FIXED_M", "1280")
    monkeypatch.setenv("VERL_TEACHER_DYN_MMAP_FILE", str(tmp_path / "m2.bin"))
    rep_pacer = SimpleNamespace(extra_env_vars={})
    rollout_pacer = SimpleNamespace(engine_kwargs={}, gpu_memory_utilization=0.9)
    _configure_teacher_follow_replicas([rep_pacer], rollout_pacer, distill)
    vllm_pacer = rollout_pacer.engine_kwargs["vllm"]
    assert vllm_pacer["max_num_batched_tokens"] == 1280
    assert "scheduler_cls" not in vllm_pacer


@pytest.mark.parametrize(
    "bad_spec",
    [
        "[]",
        "[[0.5, 1024, 0.3, 256, 512]]",  # missing r_min == 0.0
        "[[0.0, 128, 0.5, 64, 128]]",  # m_max < 256
        "[[0.0, 1024, 0.0, 64, 128]]",  # d_max <= 0
    ],
)
def test_invalid_dyn_tiers_rejected(bad_spec):
    with pytest.raises(ValueError):
        parse_dyn_tiers(bad_spec)


def test_inflight_window_caps_mid_queue_without_blocking_done_and_resets_interstep_dwell(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "inflight.bin"))
    trace_dir = tmp_path / "trace_inflight"
    now = [1_000_000_000]

    # d_max=1.0 (unthrottled Tier 2 / safety boost), M_max=1024, inflight_window=2 -> cap = 2048 tokens
    tiers = [
        [0.50, 1024, 1.00, 256, 0, 30.0],
        [0.00, 1024, 1.00, 128, 0, 30.0],
    ]
    p0 = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=2,
        batch_size=4,
        inflight_window=2,
        trace_dir=str(trace_dir),
        clock_ns=lambda: now[0],
    )
    p1 = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=1,
        num_workers=2,
        batch_size=4,
        inflight_window=2,
        trace_dir=str(trace_dir),
        clock_ns=lambda: now[0],
    )

    async def run():
        # Simulate +12.0s idle gap before Step 1 registers any sequences
        now[0] += 12_000_000_000
        states = [StudentTokenState() for _ in range(4)]
        for idx, st in enumerate(states):
            st.set_prompt(list(range(32)))
            st.update_response(list(range(1000)))  # 1032 total -> aligned 1025
            (p0 if idx % 2 == 0 else p1).register_sequence(f"s{idx}", st)

        # Admit 2 mid-follow hops across workers: 1025 + 1025 = 2050 >= 2 * 1024
        ok0, _ = p0.try_claim_mid_dispatch(1025)
        assert ok0
        p0.set_in_flight_mid("s0", True, 1025)

        ok1, _ = p1.try_claim_mid_dispatch(1025)
        assert ok1
        p1.set_in_flight_mid("s1", True, 1025)

        assert p0.snapshot_global_state()["inflight_mid_tokens"] == 2050

        # 3rd mid-follow hop is held on client because 2050 + 1025 > 2048
        ok2, wait_s = p0.try_claim_mid_dispatch(1025)
        assert not ok2 and wait_s == pytest.approx(0.004)

        # Finished sequence s3 bypasses inflight_window completely
        states[3].mark_done()
        sub3, is_done3 = await asyncio.wait_for(p1.wait_and_admit("s3", states[3], 0), timeout=0.2)
        assert (sub3, is_done3) == (1032, True)

        # Completing s0's hop frees inflight capacity -> s2 is immediately admitted
        p0.set_in_flight_mid("s0", False, 0)
        assert p1.snapshot_global_state()["inflight_mid_tokens"] == 1025
        ok2_retry, _ = p0.try_claim_mid_dispatch(1025)
        assert ok2_retry

        # Advance 1.2s in Tier 0, drop to Tier 1, advance 0.8s, and unregister all
        now[0] += 1_200_000_000
        states[0].mark_done()
        states[1].mark_done()
        p0.snapshot_global_state()
        now[0] += 800_000_000
        states[2].mark_done()
        rec1 = None
        for idx in range(4):
            rec1 = (p0 if idx % 2 == 0 else p1).unregister_sequence(f"s{idx}")
        assert rec1 is not None
        # Total step 1 dwell is 1.2 + 0.8 = 2.0s (excludes the 12.0s pre-step gap)
        total_dwell_1 = sum(t["dwell_s"] for t in rec1["tiers"])
        assert total_dwell_1 == pytest.approx(2.0, abs=0.02)

        # Simulate +15.0s inter-step update_actor + update_weights gap before Step 2
        now[0] += 15_000_000_000
        st_next = StudentTokenState()
        st_next.set_prompt(list(range(32)))
        p0.register_sequence("step2-s0", st_next)
        now[0] += 500_000_000
        st_next.mark_done()
        rec2 = p0.unregister_sequence("step2-s0")
        assert rec2 is not None
        total_dwell_2 = sum(t["dwell_s"] for t in rec2["tiers"])
        assert total_dwell_2 == pytest.approx(0.5, abs=0.02)

    try:
        asyncio.run(run())
    finally:
        p0.close()
        p1.close()


def test_done_dispatch_charges_duty_budget_while_remaining_zero_blocking(tmp_path):
    mmap_path = init_dyn_mmap_file(str(tmp_path / "charge_done.bin"))
    now = [2_000_000_000]
    # M_max=2048, d_max=0.50, tau_ms=50.0 -> 2048 done tokens consume 50ms / 0.50 = 100ms duty window
    tiers = [[0.0, 2048, 0.50, 256, 0, 50.0]]
    pacer = DynamicTeacherPacer(
        tiers,
        mmap_file=mmap_path,
        worker_idx=0,
        num_workers=1,
        batch_size=4,
        b_safe_max=500000,
        charge_done_tokens=True,
        clock_ns=lambda: now[0],
    )

    async def run():
        s_done = StudentTokenState()
        s_done.set_prompt(list(range(48)))
        s_mid = StudentTokenState()
        s_mid.set_prompt(list(range(48)))
        pacer.register_sequence("done_seq", s_done)
        pacer.register_sequence("mid_seq", s_mid)

        # Small <64-token streaming chunks do not lose exact visibility on snapshot_global_state or mark_done
        s_mid.update_response(list(range(20)))
        assert pacer.snapshot_global_state()["backlog_tokens"] == 48 + 68

        # Finish done_seq with 2048 total tokens: dispatches immediately with zero wait AND sets 100ms mid cooldown
        s_done.update_response(list(range(2000)))
        s_done.mark_done()
        sub_done, is_done = await asyncio.wait_for(pacer.wait_and_admit("done_seq", s_done, 0), timeout=0.2)
        assert (sub_done, is_done) == (2048, True)
        pacer.update_scored_len("done_seq", 2048)

        # Subsequent mid-follow hop sees the 100ms cooldown from done_seq's GPU work
        now[0] += 20_000_000  # +20ms: ~80ms cooldown remaining
        ok_mid, wait_s = pacer.try_claim_mid_dispatch(513)
        assert not ok_mid and 0.070 <= wait_s <= 0.085

        # A second finished sequence STILL dispatches immediately despite active cooldown
        s_done2 = StudentTokenState()
        s_done2.set_prompt(list(range(100)))
        s_done2.mark_done()
        pacer.register_sequence("done_seq2", s_done2)
        sub_done2, is_done2 = await asyncio.wait_for(pacer.wait_and_admit("done_seq2", s_done2, 0), timeout=0.2)
        assert (sub_done2, is_done2) == (100, True)

        # Advance past cooldown (+90ms) -> mid-follow resumes normally
        now[0] += 90_000_000
        ok_mid2, _ = pacer.try_claim_mid_dispatch(513)
        assert ok_mid2

        for sid in ("done_seq", "mid_seq", "done_seq2"):
            pacer.unregister_sequence(sid)

    try:
        asyncio.run(run())
    finally:
        pacer.close()
