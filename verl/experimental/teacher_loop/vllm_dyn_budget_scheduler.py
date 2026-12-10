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
"""Lightweight Teacher vLLM Scheduler subclass for N_active-aware dynamic token budget M_max."""

from __future__ import annotations

import logging
import os

from vllm.v1.core.sched.scheduler import Scheduler

logger = logging.getLogger(__name__)


class TeacherVllmDynamicBudgetScheduler(Scheduler):
    """Update ``max_num_scheduled_tokens = M_max(N_active)`` on tier transitions only.

    Preserves native vLLM ``priority`` scheduling and full ``max_num_running_reqs``
    (never capping active request count to a small rectangle B, and never returning
    an empty schedule when requests are waiting).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._orig_max_num_scheduled_tokens = self.max_num_scheduled_tokens
        self._dyn_tokens = self.max_num_scheduled_tokens
        self._state_file = os.environ.get("VERL_TEACHER_DYN_STATE_FILE")
        self._state_sig = None
        if self._state_file:
            self._read_budget()
        logger.warning(
            "TeacherVllmDynamicBudgetScheduler active: initial_m_max=%d engine_cap=%d max_num_running_reqs=%d",
            self._dyn_tokens,
            self._orig_max_num_scheduled_tokens,
            self.max_num_running_reqs,
        )

    def _read_budget(self) -> None:
        stat = os.stat(self._state_file)
        sig = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if sig != self._state_sig:
            with open(self._state_file, encoding="utf-8") as stream:
                tokens = int(stream.read().strip())
            if tokens < 256:
                raise ValueError(f"Invalid dynamic Teacher token budget: {tokens}")
            self._dyn_tokens = tokens
            self._state_sig = sig

    def _has_urgent_priority0_prefill(self) -> bool:
        for req in getattr(self, "waiting", ()):
            if getattr(req, "priority", 1) == 0:
                return True
        for req in getattr(self, "running", ()):
            if getattr(req, "priority", 1) == 0 and (
                getattr(req, "num_computed_tokens", 0) < getattr(req, "num_prompt_tokens", 0)
            ):
                return True
        return False

    def schedule(self, *args, **kwargs):
        if self._state_file:
            try:
                self._read_budget()
            except (OSError, ValueError):
                logger.exception("Cannot read Teacher dynamic budget state; retaining last valid M_max")
            if self._has_urgent_priority0_prefill():
                self.max_num_scheduled_tokens = self._orig_max_num_scheduled_tokens
            else:
                self.max_num_scheduled_tokens = min(self._orig_max_num_scheduled_tokens, max(256, self._dyn_tokens))
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = self._orig_max_num_scheduled_tokens
