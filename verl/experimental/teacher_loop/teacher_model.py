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
import logging
import os
from uuid import uuid4

from omegaconf import DictConfig, OmegaConf

from verl.experimental.teacher_loop.teacher_dynamic_budget import (
    get_dyn_budget_config_from_env,
    init_dyn_mmap_file,
    write_dyn_budget_state,
)
from verl.experimental.teacher_loop.teacher_rectangle import get_rect_config_from_env, write_rect_state
from verl.single_controller.ray.base import RayResourcePool, split_resource_pool
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.ray_utils import auto_await
from verl.workers.config import DistillationConfig, DistillationTeacherModelConfig
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import get_rollout_replica_class

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _configure_teacher_follow_replicas(replicas, rollout_config, distillation_config, raise_kv_floor=True) -> None:
    """Enable follow-only engine settings on Teacher replicas.

    Batch invariance is separately controlled by inference.full_determinism;
    enabling follow alone does not turn it on. The KV floor is needed because
    follow retains live prefixes; the student-copied gpu_memory_utilization is often
    too small. Override via distillation.teacher_follow_min_gpu_memory_utilization
    or teacher engine_kwargs.vllm.gpu_memory_utilization.

    teacher_follow_priority switches the Teacher engine to priority scheduling
    so requests for finished sequences can overtake queued mid-follow hops.
    teacher_follow_max_num_batched_tokens and teacher_follow_async_scheduling
    keep Teacher steps short, so such a request starts in the next step.
    """
    for replica in replicas:
        replica.teacher_follow = True
        # Set before the Ray server imports vLLM, not only in server.__init__:
        # vLLM may cache environment-dependent backend decisions during import.
        if getattr(rollout_config, "full_determinism", False):
            extra_env = getattr(replica, "extra_env_vars", None)
            if isinstance(extra_env, dict):
                extra_env["VLLM_BATCH_INVARIANT"] = "1"
    min_util = float(distillation_config.teacher_follow_min_gpu_memory_utilization)
    engine_kwargs = getattr(rollout_config, "engine_kwargs", None)
    if engine_kwargs is None:
        if distillation_config.teacher_follow_priority:
            raise ValueError("teacher_follow_priority needs Teacher engine_kwargs to set vLLM scheduling_policy")
        return
    vllm_ek = engine_kwargs.setdefault("vllm", {})
    if distillation_config.teacher_follow_priority:
        vllm_ek["scheduling_policy"] = "priority"
    step_tokens = int(distillation_config.teacher_follow_max_num_batched_tokens or 0)
    if step_tokens > 0:
        configured = vllm_ek.get("max_num_batched_tokens") or getattr(rollout_config, "max_num_batched_tokens", None)
        if configured is not None and int(configured) != step_tokens:
            logger.warning(
                "teacher_follow sets Teacher max_num_batched_tokens to %d (was %s); "
                "set distillation.teacher_follow_max_num_batched_tokens=0 to keep the engine value.",
                step_tokens,
                configured,
            )
        vllm_ek["max_num_batched_tokens"] = step_tokens
    if not distillation_config.teacher_follow_async_scheduling:
        vllm_ek["async_scheduling"] = False
    rect_cfg = get_rect_config_from_env()
    if rect_cfg is not None:
        dynamic = rect_cfg.get("dynamic_spec")
        capacity = max(row[3] for row in dynamic) if dynamic else rect_cfg["rect_b"] * rect_cfg["rect_t"]
        vllm_ek["max_num_batched_tokens"] = int(os.environ.get("FOPD_RECT_ENGINE_TOKENS") or capacity)
        if dynamic:
            if vllm_ek["max_num_batched_tokens"] < capacity:
                raise ValueError("FOPD_RECT_ENGINE_TOKENS must cover every dynamic tier, including drain")
            # Teacher and AgentLoop managers are constructed in this process,
            # in that order. Pass the same local path explicitly to both actors.
            state_file = rect_cfg.get("state_file") or f"/tmp/fopd-rect-state-{uuid4().hex}.txt"
            os.environ["VERL_TEACHER_RECT_STATE_FILE"] = state_file
            initial = min((row for row in dynamic if row[0] >= 0), key=lambda row: row[3])
            write_rect_state(state_file, initial[1], initial[3])
        vllm_ek["async_scheduling"] = False
        vllm_ek["scheduler_cls"] = "verl.experimental.teacher_loop.vllm_rect_scheduler.TeacherVllmRectangleScheduler"
        for replica in replicas:
            extra_env = getattr(replica, "extra_env_vars", None)
            if isinstance(extra_env, dict):
                extra_env["VERL_TEACHER_RECT_B"] = str(rect_cfg["rect_b"])
                if dynamic:
                    extra_env["VERL_TEACHER_RECT_STATE_FILE"] = state_file
    dyn_cfg = get_dyn_budget_config_from_env()
    if dyn_cfg is not None:
        mmap_file = dyn_cfg.get("mmap_file") or f"/tmp/fopd-dyn-mmap-{uuid4().hex}.bin"
        init_dyn_mmap_file(mmap_file)
        os.environ["VERL_TEACHER_DYN_MMAP_FILE"] = mmap_file
        vllm_ek["async_scheduling"] = False
        if dyn_cfg["dynamic_engine_m"]:
            max_tier_m = max(int(row[1]) for row in dyn_cfg["tiers"])
            cap = int(os.environ.get("FOPD_DYN_ENGINE_CAP") or max_tier_m)
            if cap < max_tier_m:
                raise ValueError("FOPD_DYN_ENGINE_CAP must cover the maximum M_max across all dynamic tiers")
            vllm_ek["max_num_batched_tokens"] = cap
            state_file = dyn_cfg.get("state_file") or f"/tmp/fopd-dyn-state-{uuid4().hex}.txt"
            os.environ["VERL_TEACHER_DYN_STATE_FILE"] = state_file
            write_dyn_budget_state(state_file, int(dyn_cfg["tiers"][0][1]))
            vllm_ek["scheduler_cls"] = (
                "verl.experimental.teacher_loop.vllm_dyn_budget_scheduler.TeacherVllmDynamicBudgetScheduler"
            )
            for replica in replicas:
                extra_env = getattr(replica, "extra_env_vars", None)
                if isinstance(extra_env, dict):
                    extra_env["VERL_TEACHER_DYN_STATE_FILE"] = state_file
        else:
            vllm_ek["max_num_batched_tokens"] = int(dyn_cfg["fixed_m"])
    if not raise_kv_floor:
        return
    current = float(vllm_ek.get("gpu_memory_utilization") or getattr(rollout_config, "gpu_memory_utilization", 0) or 0)
    if current < min_util:
        vllm_ek["gpu_memory_utilization"] = min_util
        logger.warning(
            "teacher_follow raised Teacher gpu_memory_utilization from %.2f to %.2f "
            "so prefix cache can hold live follow prefixes.",
            current,
            min_util,
        )


@auto_await
async def _run_all(tasks: list[asyncio.Task]):
    await asyncio.gather(*tasks)


class TeacherModelManager:
    """Teacher model manager."""

    def __init__(
        self,
        distillation_config: DistillationConfig,
        teacher_model_config: DistillationTeacherModelConfig,
        resource_pool: RayResourcePool,
        gpus_per_node: int | None = None,
    ):
        """
        Initialize the teacher model manager.

        Args:
            distillation_config (DistillationConfig): Distillation configuration.
            teacher_model_config (DistillationTeacherModelConfig): Teacher model configuration.
            resource_pool (RayResourcePool): Teacher resource pool (the Student pool when
                teacher_placement="student").
            gpus_per_node (int, optional): GPUs per node of resource_pool; defaults to the
                distillation pool's.
        """

        # Need dataclass conversion for max_logprobs handling in post_init
        self.distillation_config = distillation_config
        self.teacher_model_config = teacher_model_config
        self.resource_pool = resource_pool
        self.gpus_per_node = gpus_per_node or distillation_config.n_gpus_per_node
        self.on_student_gpus = distillation_config.teacher_placement == "student"
        self._initialize_llm_servers()
        self._initialize_load_balancer_handle()

    def _initialize_llm_servers(self):
        teacher_model_config = self.teacher_model_config
        per_replica_world_size = teacher_model_config.per_replica_world_size
        num_replicas = teacher_model_config.num_replicas
        expected_pool_size = num_replicas * per_replica_world_size
        if self.resource_pool.world_size != expected_pool_size:
            raise ValueError(
                f"Teacher {teacher_model_config.key!r} expected sub-pool of size "
                f"{expected_pool_size} (num_replicas={num_replicas} * "
                f"per_replica_world_size={per_replica_world_size}), but got "
                f"{self.resource_pool.world_size}."
            )

        gpus_per_node = self.gpus_per_node
        rollout_replica_class = get_rollout_replica_class(teacher_model_config.inference.name)
        rollout_config = teacher_model_config.inference
        # Keep the model path unresolved until the rollout server actor is
        # placed. Each server backend converts this DictConfig to HFModelConfig
        # in its own process, so HDFS models are copied into that node's local
        # cache instead of the controller's local /tmp.
        model_config = OmegaConf.create(
            {
                "_target_": "verl.workers.config.HFModelConfig",
                "path": teacher_model_config.model_path,
            }
        )
        name_suffix = (teacher_model_config.key or "").replace("/", "_")
        if self.on_student_gpus:
            name_suffix = f"{name_suffix}_on_student"
        self.rollout_replicas = [
            rollout_replica_class(
                replica_rank=replica_rank,
                config=rollout_config,
                model_config=model_config,
                gpus_per_node=gpus_per_node,
                is_teacher_model=True,
                name_suffix=name_suffix,
            )
            for replica_rank in range(num_replicas)
        ]
        if self.distillation_config.teacher_follow:
            # On Student GPUs the Teacher's KV budget is fixed explicitly (kv_cache_memory_bytes);
            # the follow floor would claim most of a GPU the Student and Actor share.
            _configure_teacher_follow_replicas(
                self.rollout_replicas,
                rollout_config,
                self.distillation_config,
                raise_kv_floor=not self.on_student_gpus,
            )
        if self.on_student_gpus:
            for replica in self.rollout_replicas:
                # Zero disables the SM cap while preserving the Teacher role for
                # shared-GPU diagnostics and avoiding inherited Student exclusions.
                replica.extra_env_vars["VERL_GREEN_SMS"] = str(self.distillation_config.teacher_green_sms)
        split_resource_pools = split_resource_pool(self.resource_pool, split_size=per_replica_world_size)
        assert len(split_resource_pools) == len(self.rollout_replicas)
        self._validate_replica_node_alignment(split_resource_pools, per_replica_world_size, gpus_per_node)
        _run_all(
            [
                server.init_colocated(resource_pool)
                for server, resource_pool in zip(self.rollout_replicas, split_resource_pools, strict=True)
            ]
        )
        self.server_handles = [server._server_handle for server in self.rollout_replicas]
        self.server_addresses = [server._server_address for server in self.rollout_replicas]

    def _validate_replica_node_alignment(self, replica_pools, per_replica_world_size, gpus_per_node):
        """Verify that each replica occupies the expected number of nodes.

        `per_replica_world_size` (W below) is the GPU count of a *single* inference
        replica — the product of the replica's inference-time parallelism
        (tensor_model_parallel_size * data_parallel_size * pipeline_model_parallel_size).
        It is not the teacher's total GPU footprint (`num_replicas * W`).

        `split_resource_pool` walks bundles linearly and is oblivious to node
        boundaries, so a replica's sub-pool can end up touching more nodes than W
        implies when W does not divide the node layout cleanly.

        Example (P = n_gpus_per_node = 4, two teachers with W=3 and W=4):

                node 0                  node 1
                [0 1 2 3]               [4 5 6 7]         ← bundle idx

            teacher A (W=3):
                [A A A .]               [. . . .]          expected span 1, observed 1  ✓
            teacher B (W=4):
                [. . . B]               [B B B .]          expected span 1, observed 2  ✗

        Teacher B's one replica (W=4) is expected to stay on a single node, but the
        linear split dropped it on bundles 3-6 — straddling nodes 0 and 1.
        """
        key = self.teacher_model_config.key
        P = gpus_per_node
        W = per_replica_world_size
        expected_span = (W + P - 1) // P
        for i, sub_pool in enumerate(replica_pools):
            start = sub_pool.start_bundle_index
            first_node = start // P
            last_node = (start + W - 1) // P
            observed_span = last_node - first_node + 1
            if observed_span != expected_span:
                raise ValueError(
                    f"Teacher {key!r} replica {i} sub-pool bundles [{start}, {start + W}) "
                    f"span {observed_span} node(s) but per_replica_world_size {W} with "
                    f"n_gpus_per_node {P} expects {expected_span}. Reorder teachers or "
                    f"adjust num_replicas / inference parallelism so each replica sub-pool "
                    f"aligns to node boundaries."
                )

    def _initialize_load_balancer_handle(self):
        from verl.workers.rollout.router import get_router_handle

        self.load_balancer_handle = get_router_handle(
            servers=dict(zip(self.server_addresses, self.server_handles, strict=True)),
            router_config_path=self.teacher_model_config.inference.router_config_path,
        )


class MultiTeacherModelManager:
    """Manages one inner `TeacherModelManager` per teacher model, keyed by each teacher's `key`."""

    def __init__(
        self,
        config: DictConfig,
        resource_pool: RayResourcePool,
        gpus_per_node: int | None = None,
    ):
        """
        Initialize the multi-teacher model manager.

        Args:
            config (DictConfig): Full configuration.
            resource_pool (RayResourcePool): Combined resource pool for all teachers.
            gpus_per_node (int, optional): GPUs per node of resource_pool, if it is not the
                distillation pool.
        """
        self.config = config
        self.distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)

        self.resource_pool = resource_pool
        self.gpus_per_node = gpus_per_node
        self.teacher_model_managers: dict[str, TeacherModelManager] = {}
        self.server_addresses: dict[str, list[str]] = {}
        self.server_handles: dict[str, list] = {}
        self.load_balancer_handle: dict[str, object] = {}

        self._initialize_teacher_model_managers()

    def _initialize_teacher_model_managers(self):
        teacher_models = self.distillation_config.teacher_models
        split_sizes = [teacher.world_size for teacher in teacher_models.values()]
        split_pools = split_resource_pool(self.resource_pool, split_size=split_sizes)

        for (key, teacher_model_config), teacher_pool in zip(teacher_models.items(), split_pools, strict=True):
            manager = TeacherModelManager(
                distillation_config=self.distillation_config,
                teacher_model_config=teacher_model_config,
                resource_pool=teacher_pool,
                gpus_per_node=self.gpus_per_node,
            )
            self.teacher_model_managers[key] = manager
            self.server_addresses[key] = manager.server_addresses
            self.server_handles[key] = manager.server_handles
            self.load_balancer_handle[key] = manager.load_balancer_handle

    @auto_await
    async def sleep(self):
        """Drain scoring and release Teacher memory before colocated training."""
        await asyncio.gather(
            *[
                replica.sleep()
                for manager in self.teacher_model_managers.values()
                for replica in manager.rollout_replicas
            ]
        )

    @auto_await
    async def wake_up(self):
        """Restore the frozen Teacher weights for the next scoring batch."""
        await asyncio.gather(
            *[
                replica.wake_up()
                for manager in self.teacher_model_managers.values()
                for replica in manager.rollout_replicas
            ]
        )

    def get_client(self) -> dict[str, LLMServerClient]:
        """Get the LLMServerClient for each teacher model."""
        teacher_clients = {}
        for key, manager in self.teacher_model_managers.items():
            teacher_clients[key] = LLMServerClient(
                config=self.config,
                load_balancer_handle=manager.load_balancer_handle,
            )
        return teacher_clients
