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
"""Limit Teacher admission to B active sequences per engine step, retaining PP in-flight requests."""

from __future__ import annotations

import logging
import os

from vllm.v1.core.sched.scheduler import Scheduler

logger = logging.getLogger(__name__)


class TeacherVllmRectangleScheduler(Scheduler):
    """Cap newly admitted waiting requests per step so active work stays within ``VERL_TEACHER_RECT_B``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._rect_b = int(os.environ.get("VERL_TEACHER_RECT_B") or 0)
        self._orig_max_num_running_reqs = self.max_num_running_reqs
        self._orig_max_num_scheduled_tokens = self.max_num_scheduled_tokens
        self._rect_tokens = self.max_num_scheduled_tokens
        self._state_file = os.environ.get("VERL_TEACHER_RECT_STATE_FILE")
        self._state_mtime_ns = None
        if self._state_file:
            self._read_budget()  # Initial state must exist before the engine starts.
        logger.warning(
            "TeacherVllmRectangleScheduler active: rect_b=%d orig_max_num_running_reqs=%d",
            self._rect_b,
            self._orig_max_num_running_reqs,
        )

    def _read_budget(self):
        stat = os.stat(self._state_file)
        # Atomic replacement can happen within one filesystem timestamp tick.
        modified = (stat.st_mtime_ns, stat.st_ino, stat.st_size)
        if modified != self._state_mtime_ns:
            with open(self._state_file, encoding="utf-8") as stream:
                b, tokens = map(int, stream.read().split())
            if b < 0 or tokens < 256:
                raise ValueError("Invalid dynamic Teacher rectangle state")
            self._rect_b, self._rect_tokens = b, tokens
            self._state_mtime_ns = modified

    def schedule(self, *args, **kwargs):
        if self._state_file:
            try:
                self._read_budget()
            except (OSError, ValueError):
                logger.exception("Cannot read Teacher rectangle state; retaining last valid budget")

        orig_max = self._orig_max_num_running_reqs
        current_step = getattr(self, "current_step", 0)
        eligible_running = sum(
            1
            for req in self.running
            if (
                (req.num_tokens_with_spec + req.num_output_placeholders - req.num_computed_tokens) > 0
                and current_step >= getattr(req, "next_decode_eligible_step", 0)
                and not (
                    req.num_output_placeholders > 0
                    and req.num_computed_tokens + 2 - req.num_output_placeholders
                    >= req.num_prompt_tokens + req.max_tokens
                )
            )
        )
        if self._rect_b > 0:
            admit_allowance = max(0, self._rect_b - eligible_running)
            self.max_num_running_reqs = min(orig_max, len(self.running) + admit_allowance)
        else:
            self.max_num_running_reqs = orig_max
        if self._state_file:
            self.max_num_scheduled_tokens = min(self._orig_max_num_scheduled_tokens, max(256, self._rect_tokens))
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_running_reqs = orig_max
            self.max_num_scheduled_tokens = self._orig_max_num_scheduled_tokens
