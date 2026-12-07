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
        logger.warning(
            "TeacherVllmRectangleScheduler active: rect_b=%d orig_max_num_running_reqs=%d",
            self._rect_b,
            self._orig_max_num_running_reqs,
        )

    def schedule(self, *args, **kwargs):
        if self._rect_b <= 0:
            return super().schedule(*args, **kwargs)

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
        admit_allowance = max(0, self._rect_b - eligible_running)
        self.max_num_running_reqs = min(orig_max, len(self.running) + admit_allowance)
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_running_reqs = orig_max
