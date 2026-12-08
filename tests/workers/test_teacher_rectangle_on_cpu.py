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
"""CPU tests for rectangle-based greedy Teacher follow scheduling and stitching."""

import random

import pytest

from tests.workers.test_teacher_follow_on_cpu import _oneshot_rows, teacher_topk_equivalent
from verl.experimental.teacher_loop.teacher_follow import FOLLOW_KV_BLOCK_SIZE, TeacherFollowAccumulator
from verl.experimental.teacher_loop.teacher_rectangle import (
    RectangleQueueCore,
    follow_submit_len_rect,
    get_rect_config_from_env,
)


def test_follow_submit_len_rect_alignment_and_slicing():
    assert follow_submit_len_rect(seq_len=16, student_done=False, scored_seq_len=0, rect_t=64) == 0
    assert follow_submit_len_rect(seq_len=17, student_done=False, scored_seq_len=0, rect_t=64) == 17
    assert follow_submit_len_rect(seq_len=200, student_done=False, scored_seq_len=0, rect_t=64) == 49
    assert follow_submit_len_rect(seq_len=200, student_done=False, scored_seq_len=49, rect_t=64) == 113

    assert follow_submit_len_rect(seq_len=90, student_done=True, scored_seq_len=49, rect_t=64) == 90
    assert follow_submit_len_rect(seq_len=200, student_done=True, scored_seq_len=49, rect_t=64) == 113
    assert follow_submit_len_rect(seq_len=25, student_done=True, scored_seq_len=0, rect_t=16) == 25


@pytest.mark.parametrize("uncapped_final", [False, True])
@pytest.mark.parametrize("rect_t", [64, 256])
def test_rect_stitching_matches_oneshot_without_holes(monkeypatch, rect_t: int, uncapped_final: bool):
    monkeypatch.setenv("FOPD_RECT_FINAL_UNCAPPED", str(int(uncapped_final)))
    rng = random.Random(42 + rect_t)
    width = 2
    prompt_len = rng.randint(60, 120)
    total_len = prompt_len + rng.randint(150, 420)
    full_ids, full_lps = _oneshot_rows(total_len, width)

    acc = TeacherFollowAccumulator(width)
    cur_len = prompt_len
    done = False
    hops = 0

    while not (done and acc.scored_seq_len >= cur_len):
        submit_len = follow_submit_len_rect(cur_len, done, acc.scored_seq_len, rect_t)
        if submit_len > acc.scored_seq_len:
            hops += 1
            cached = acc.scored_seq_len // FOLLOW_KV_BLOCK_SIZE * FOLLOW_KV_BLOCK_SIZE
            suffix_ids = full_ids[cached : submit_len - 1] + [full_ids[-1]]
            suffix_lps = full_lps[cached : submit_len - 1] + [full_lps[-1]]
            acc.apply(
                seq_len=submit_len,
                num_cached=cached,
                extracted_ids=suffix_ids,
                extracted_lps=suffix_lps,
                decode_ids=full_ids[submit_len - 1],
                decode_lps=full_lps[submit_len - 1],
            )
            if done and acc.scored_seq_len >= total_len:
                break
        if not done:
            cur_len = min(total_len, cur_len + rng.randint(1, 37))
            if cur_len >= total_len:
                done = True

    assert hops >= 2
    ids_out, lps_out = acc.finalize()
    expected_ids = full_ids[:-1] + [[0] * width]
    expected_lps = full_lps[:-1] + [[0.0] * width]
    import torch

    ok, msg = teacher_topk_equivalent(
        ids_out,
        lps_out,
        torch.tensor(expected_ids, dtype=torch.int32),
        torch.tensor(expected_lps, dtype=torch.float32),
    )
    assert ok, msg


def test_rectangle_queue_done_first_and_largest_pending_first():
    core = RectangleQueueCore(rect_b=3, rect_t=64, window=4)
    for sid in ("s1", "s2", "s3", "s4", "s5"):
        core.register_sequence(sid)

    # s1: 33 tokens pending, s2: 120, s3: 100, s4: 80, s5: done with 20 tokens
    core.upsert_candidate("s1", 0, 33, False, now=1.0)
    core.upsert_candidate("s2", 0, 120, False, now=1.2)
    core.upsert_candidate("s3", 0, 100, False, now=1.1)
    core.upsert_candidate("s4", 0, 80, False, now=1.3)
    core.upsert_candidate("s5", 100, 120, True, now=1.4)

    batch_id, chosen, retry = core.select_next_batch(now=1.4)
    assert retry is None
    assert batch_id == 1
    assert [sid for sid, _ in chosen] == ["s5", "s2", "s3"]
    assert dict(chosen) == {"s5": 120, "s2": 49, "s3": 49}

    # Release all slots in batch 1 and check tie-break by longest wait when pending is equal
    assert not core.release_slot(batch_id, "s5")
    assert not core.release_slot(batch_id, "s2")
    assert core.release_slot(batch_id, "s3")
    assert len(core.in_flight_batches) == 0


def test_uncapped_final_keeps_mid_slice_and_window_limits(monkeypatch):
    monkeypatch.setenv("FOPD_RECT_FINAL_UNCAPPED", "1")
    core = RectangleQueueCore(rect_b=1, rect_t=64, window=1, min_batch_tokens=0)
    core.upsert_candidate("mid", 49, 400, False, now=0)
    batch, chosen, _ = core.select_next_batch(now=0)
    assert chosen == [("mid", 113)]
    core.upsert_candidate("done", 49, 400, True, now=0)
    assert core.select_next_batch(now=0)[0] is None
    core.release_slot(batch, "mid")
    assert core.select_next_batch(now=0)[1] == [("done", 400)]


def test_rectangle_queue_fill_threshold_timeout_and_window_cap():
    core = RectangleQueueCore(rect_b=2, rect_t=64, window=2, min_batch_tokens=96, max_wait_s=0.02)
    for sid in ("a", "b", "c", "d", "e", "f"):
        core.register_sequence(sid)

    # Tiny fragments (2 x 17 = 34 < 0.75 * 128 = 96) should wait until max_wait_s
    core.upsert_candidate("a", 0, 17, False, now=10.0)
    core.upsert_candidate("b", 0, 17, False, now=10.05)
    batch_id, chosen, retry = core.select_next_batch(now=10.01)
    assert batch_id is None
    assert chosen == []
    assert retry is not None and 0.009 <= retry <= 0.011

    batch_id, chosen, _ = core.select_next_batch(now=10.021)
    assert batch_id == 1
    assert [sid for sid, _ in chosen] == ["a", "b"]

    # Fill window=2
    core.upsert_candidate("c", 0, 80, False, now=10.52)
    core.upsert_candidate("d", 0, 80, False, now=10.52)
    batch_id2, _, _ = core.select_next_batch(now=10.52)
    assert batch_id2 == 2

    # Third mid-batch blocked by window=2
    core.upsert_candidate("e", 0, 80, False, now=10.53)
    core.upsert_candidate("f", 0, 80, False, now=10.53)
    blocked_id, _, _ = core.select_next_batch(now=10.53)
    assert blocked_id is None

    # Finished requests get priority without silently expanding the PP window.
    core.upsert_candidate("e", 0, 80, True, now=10.54)
    assert core.select_next_batch(now=10.54)[0] is None
    core.release_slot(batch_id, "a")
    core.release_slot(batch_id, "b")
    burst_id, burst_chosen, _ = core.select_next_batch(now=10.54)
    assert burst_id == 3
    assert burst_chosen[0][0] == "e"

    # Unregister cleans up residual in-flight slots with no leaks
    for sid in ("a", "b", "c", "d", "e", "f"):
        core.unregister_sequence(sid)
    assert len(core.in_flight_batches) == 0


def test_get_rect_config_from_env(monkeypatch):
    monkeypatch.delenv("FOPD_RECT_B", raising=False)
    monkeypatch.delenv("FOPD_RECT_T", raising=False)
    assert get_rect_config_from_env(default_pp_size=4) is None

    monkeypatch.setenv("FOPD_RECT_B", "4")
    monkeypatch.setenv("FOPD_RECT_T", "512")
    monkeypatch.delenv("FOPD_RECT_WINDOW", raising=False)
    cfg = get_rect_config_from_env(default_pp_size=4)
    assert cfg == {
        "rect_b": 4,
        "rect_t": 512,
        "window": 4,
        "min_batch_tokens": 256,
        "max_wait_s": 0.02,
        "duty_fraction": 1.0,
    }


def test_pacing_drains_bounded_window_then_waits():
    core = RectangleQueueCore(rect_b=1, rect_t=64, window=2, min_batch_tokens=0, duty_fraction=0.25)
    for sid in ("a", "b", "c"):
        core.upsert_candidate(sid, 0, 100, False, now=10)
    a = core.select_next_batch(now=10)[0]
    b = core.select_next_batch(now=10)[0]
    core.release_slot(a, "a", now=11)
    assert core.select_next_batch(now=11) == (None, [], None)
    core.release_slot(b, "b", now=12)
    assert core.select_next_batch(now=12) == (None, [], 6)
    assert core.select_next_batch(now=17) == (None, [], 1)
    assert core.select_next_batch(now=18)[1] == [("c", 49)]


def test_student_completion_lifts_pacing_for_entire_tail():
    core = RectangleQueueCore(rect_b=1, rect_t=64, window=1, min_batch_tokens=0, duty_fraction=0.1)
    core.upsert_candidate("a", 0, 200, False, now=10)
    bid = core.select_next_batch(now=10)[0]
    core.release_slot(bid, "a", now=11)
    core.upsert_candidate("a", 49, 200, False, now=11)
    assert core.select_next_batch(now=11)[2] == 9
    core.upsert_candidate("a", 49, 200, True, now=11)
    bid, chosen, _ = core.select_next_batch(now=11)
    assert chosen == [("a", 113)]
    core.release_slot(bid, "a", now=11.2)
    core.upsert_candidate("a", 113, 200, True, now=11.2)
    assert core.select_next_batch(now=11.2)[1] == [("a", 177)]


def test_zero_duty_waits_for_every_student():
    core = RectangleQueueCore(rect_b=2, rect_t=64, min_batch_tokens=0, duty_fraction=0)
    core.upsert_candidate("a", 0, 40, True, now=0)
    core.upsert_candidate("b", 0, 40, False, now=0)
    assert core.select_next_batch(now=100) == (None, [], None)
    core.upsert_candidate("b", 0, 40, True, now=100)
    assert core.select_next_batch(now=100)[1] == [("a", 40), ("b", 40)]


def test_soft_floor_dispatches_without_waiting_for_full_rectangle():
    core = RectangleQueueCore(rect_b=4, rect_t=512)
    for sid in ("a", "b", "c", "d"):
        core.register_sequence(sid)
    core.upsert_candidate("a", 0, 300, False, now=1.0)
    batch, chosen, _ = core.select_next_batch(now=1.0)
    assert batch == 1
    assert chosen == [("a", 289)]


def test_partial_rectangles_preserve_pipeline_capacity():
    core = RectangleQueueCore(rect_b=4, rect_t=512, window=4)
    for i in range(17):
        core.upsert_candidate(str(i), 0, 300, False, now=1.0)
        batch, chosen, _ = core.select_next_batch(now=1.0)
        if i < 16:
            assert batch is not None and len(chosen) == 1
        else:
            assert batch is None
    assert core.stats_snapshot()["in_flight_sequences"] == 16


def _local_coordinator(**kwargs):
    """Exercise the actual async actor methods without starting a Ray cluster."""
    import inspect
    from types import SimpleNamespace

    from verl.experimental.teacher_loop.teacher_rectangle import TeacherRectangleCoordinator

    actor = TeacherRectangleCoordinator.__ray_metadata__.modified_class(**kwargs)

    def method(name):
        async def remote(*args):
            value = getattr(actor, name)(*args)
            return await value if inspect.isawaitable(value) else value

        return SimpleNamespace(remote=remote)

    handle = SimpleNamespace(
        **{
            name: method(name)
            for name in (
                "register_sequence",
                "unregister_sequence",
                "update_candidate",
                "acquire_slot",
                "cancel_or_release",
            )
        }
    )
    return actor, handle


@pytest.mark.parametrize("uncapped_final", [False, True])
@pytest.mark.parametrize("overtake,computed", [(False, False), (True, False), (True, True)])
def test_rectangle_finish_during_hop(monkeypatch, overtake, computed, uncapped_final):
    import asyncio
    import json

    from tests.workers.test_teacher_follow_on_cpu import (
        _assert_matches_oneshot,
        _CachingTeacher,
        _follow_manager,
        _settle,
    )
    from verl.experimental.teacher_loop.teacher_follow import StudentTokenState

    monkeypatch.setenv("FOPD_RECT_B", "1")
    monkeypatch.setenv("FOPD_RECT_T", "64")
    monkeypatch.setenv("FOPD_RECT_FINAL_UNCAPPED", str(int(uncapped_final)))

    async def run():
        actor, handle = _local_coordinator(rect_b=1, rect_t=64, window=1, min_batch_tokens=0)
        teacher = _CachingTeacher(2)
        manager = _follow_manager(teacher, width=2, overtake=overtake)
        manager.rect_coordinator = handle
        state = StudentTokenState()
        state.set_prompt(list(range(8)))
        state.update_response(list(range(100, 124)))
        task = asyncio.create_task(manager.compute_teacher_logprobs_follow(state, "r"))
        await _settle()
        teacher.release("r", 17)
        state.update_response(list(range(100, 141)))
        await _settle()
        assert teacher.calls[-1] == ("r", 49, 1)
        if computed:
            teacher.compute("r", 49)
        final_length = 180 if uncapped_final else 53
        state.update_response(list(range(100, 100 + final_length - 8)))
        state.mark_done()
        await _settle()
        if not overtake:
            assert teacher.calls[-1] == ("r", 49, 1)
            teacher.release("r", 49)
            await _settle()
        assert teacher.calls[-1] == ("r", final_length, 0)
        assert len(actor.core.in_flight_batches) == 1
        teacher.release("r", final_length)
        await _settle()
        if computed:
            assert not task.done()
            teacher.release("r", 49)
        ids, lps, extra = await asyncio.wait_for(task, 1.0)
        _assert_matches_oneshot(ids, lps, final_length, 2)
        rows = json.loads(extra["teacher_requests"])
        assert all(row["hole_fills"] == 0 for row in rows)
        assert all(row["new_tokens"] <= 64 for row in rows if not uncapped_final or row["priority"] != 0)
        assert rows[1]["overtaken"] == (overtake and not computed)
        assert not actor.core.in_flight_batches and not actor._waiters and not actor.core.registered

    asyncio.run(run())


def test_last_student_without_waiter_wakes_paced_coordinator():
    import asyncio

    async def run():
        actor, _ = _local_coordinator(rect_b=1, rect_t=64, window=1, duty_fraction=0)
        actor.register_sequence("last_student")
        pending = asyncio.create_task(actor.acquire_slot("done_student", 0, 40, True))
        await asyncio.sleep(0)
        assert not pending.done()
        actor.update_candidate("last_student", 0, 0, True)
        batch, length = await asyncio.wait_for(pending, 0.1)
        assert length == 40
        actor.cancel_or_release("done_student", batch)
        actor.unregister_sequence("done_student")
        actor.unregister_sequence("last_student")
        assert not actor.core.in_flight_batches and not actor._waiters
        assert actor.core._cooldown_until == 0

    asyncio.run(run())


def test_full_sm_drain_marker_tracks_student_lifecycle(monkeypatch, tmp_path):
    marker = tmp_path / "drain"
    monkeypatch.setenv("FOPD_RECT_DRAIN_FILE", str(marker))
    actor, _ = _local_coordinator(rect_b=1, rect_t=64)
    actor.register_sequence("a")
    actor.register_sequence("b")
    actor.update_candidate("a", 0, 40, True)
    assert not marker.exists()
    actor.update_candidate("b", 0, 40, True)
    assert marker.exists()
    actor.register_sequence("c")
    assert not marker.exists()
    actor.unregister_sequence("c")
    assert marker.exists()


@pytest.mark.parametrize("phase", ["queued", "hop", "final"])
def test_rectangle_cancellation_releases_window(monkeypatch, phase):
    import asyncio

    from tests.workers.test_teacher_follow_on_cpu import _CachingTeacher, _follow_manager, _settle
    from verl.experimental.teacher_loop.teacher_follow import StudentTokenState

    monkeypatch.setenv("FOPD_RECT_B", "1")
    monkeypatch.setenv("FOPD_RECT_T", "64")

    async def run():
        actor, handle = _local_coordinator(rect_b=1, rect_t=64, window=1, min_batch_tokens=0)
        teacher = _CachingTeacher(2)
        manager = _follow_manager(teacher, width=2, overtake=True)
        manager.rect_coordinator = handle
        if phase == "queued":
            await actor.acquire_slot("other", 0, 64, False)
        state = StudentTokenState()
        state.set_prompt(list(range(32)))
        task = asyncio.create_task(manager.compute_teacher_logprobs_follow(state, "r"))
        await _settle()
        if phase == "final":
            state.update_response(list(range(100, 121)))
            state.mark_done()
            await _settle()
            assert teacher.calls[-1] == ("r", 53, 0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1.0)
        if phase == "queued":
            actor.unregister_sequence("other")
        assert not actor.core.in_flight_batches and not actor.core.waiting and not actor._waiters
        assert not actor.core.registered

    asyncio.run(run())


@pytest.mark.parametrize("rectangle", [False, True])
def test_first_hop_scores_shared_prompt_before_using_cache(monkeypatch, rectangle):
    import asyncio
    import json
    from types import SimpleNamespace

    from tests.workers.test_teacher_follow_on_cpu import _assert_matches_oneshot, _follow_manager, _settle
    from verl.experimental.teacher_loop.teacher_follow import StudentTokenState

    monkeypatch.setenv("FOPD_RECT_B", "1")
    monkeypatch.setenv("FOPD_RECT_T", "64")

    class Teacher:
        def __init__(self):
            self.reads = []
            self.cached = 16  # Another sequence has the same first prompt block.

        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            skip = sampling_params.get("skip_reading_prefix_cache", True)
            self.reads.append(skip)
            cached = 0 if skip else self.cached
            n = len(prompt_ids)
            self.cached = (n - 1) // 16 * 16
            ids, lps = _oneshot_rows(n, 2)
            return SimpleNamespace(
                extra_fields={
                    "prompt_ids": ids[cached:],
                    "prompt_logprobs": lps[cached:],
                    "num_cached_tokens": cached,
                }
            )

    async def run():
        teacher = Teacher()
        manager = _follow_manager(teacher, width=2)
        if rectangle:
            _, manager.rect_coordinator = _local_coordinator(rect_b=1, rect_t=64, min_batch_tokens=0)
        state = StudentTokenState()
        state.set_prompt(list(range(40)))
        task = asyncio.create_task(manager.compute_teacher_logprobs_follow(state, "r"))
        await _settle()
        state.update_response(list(range(100, 120)))
        state.mark_done()
        ids, lps, extra = await asyncio.wait_for(task, 1)
        _assert_matches_oneshot(ids, lps, 60, 2)
        assert teacher.reads == [True, False]
        assert all(r["hole_fills"] == 0 for r in json.loads(extra["teacher_requests"]))

    asyncio.run(run())
