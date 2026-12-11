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
"""Default-off experimental SM90 Teacher low-HBM fused CUDA kernels for colocated OPD.

Activated ONLY when ``FOPD_FUSED_KERNEL`` is explicitly set (e.g. ``p1``, ``p3b``, ``p1+p3b``)
AND the current worker is a Green-Context Teacher worker (``int(VERL_GREEN_SMS) > 0``):

- ``p1`` / ``lm_head``:
  Stage-7 vocabulary-chunked ``lm_head`` + Online FP32 LSE + TopK-64 + unified ``decode_topk``,
  eliminating ``[M, V]`` full-vocabulary logits/logprobs HBM materialization and separate
  ``max_tokens=1`` ``lm_head`` forwards. Optional ``FOPD_LM_HEAD_MAX_M`` gates maximum ``M``.
- ``p3b`` / ``cutlass_bf16``:
  64-SM persistent BF16 CUTLASS 3.x / CuTe SM90 WGMMA Linear (with lock-free per-``pid_m`` atomic
  dynamic work-stealing for MPS co-running), gated by ``FOPD_P3B_LINEAR_MIN_M`` (default ``1792``)
  and ``FOPD_P3B_SKIP_LAST_PP`` (default ``1`` so multi-stage PP last rank avoids bottleneck inflation).

When ``FOPD_FUSED_KERNEL`` is unset or ``0``/``off``/``none``, all helpers are strict no-ops and no
CUDA extension compilation or monkey-patching occurs.
"""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import torch

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_LOADED_EXTENSIONS: dict[str, ModuleType] = {}
_EXT_P1: ModuleType | None = None
_EXT_P3B: ModuleType | None = None


def parse_fused_kernel_flags(spec: str | None = None) -> set[str]:
    """Parse ``+``- or ``;``-separated tokens from ``FOPD_FUSED_KERNEL``."""
    raw = (spec if spec is not None else os.environ.get("FOPD_FUSED_KERNEL", "")).strip().lower()
    if not raw or raw in ("0", "off", "none", "false"):
        return set()
    out: set[str] = set()
    for part in raw.replace(";", "+").split("+"):
        tok = part.strip()
        if tok:
            out.add(tok)
    return out


def is_teacher_green_process() -> bool:
    """Return True iff ``VERL_GREEN_SMS`` is a positive integer (colocated Teacher worker)."""
    val = os.environ.get("VERL_GREEN_SMS", "").strip()
    if not val:
        return False
    try:
        return int(val) > 0
    except ValueError:
        return False


def _find_cached_so(build_dir: Path, name: str) -> Path | None:
    direct = build_dir / f"{name}.so"
    if direct.is_file():
        return direct
    matches = sorted(build_dir.glob(f"{name}*.so"))
    return matches[0] if matches else None


def _default_cutlass_include_paths() -> list[str]:
    candidates = [
        os.environ.get("FOPD_CUTLASS_INCLUDE", "").strip(),
        "/usr/local/lib/python3.12/dist-packages/flashinfer/data/cutlass/include",
    ]
    with contextlib.suppress(Exception):
        import flashinfer

        fi_inc = Path(flashinfer.__file__).resolve().parent / "data" / "cutlass" / "include"
        candidates.append(str(fi_inc))
    out: list[str] = []
    for p in candidates:
        if p and os.path.isdir(p) and p not in out:
            out.append(p)
    return out


def load_sm90_cuda_extension(
    name: str,
    sources: Sequence[str | Path],
    *,
    extra_cuda_cflags: Sequence[str] | None = None,
    extra_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
) -> ModuleType:
    """JIT-compile or load an SM90 CUDA extension under node-local ``/tmp`` with ``flock``."""
    if name in _LOADED_EXTENSIONS:
        return _LOADED_EXTENSIONS[name]

    src_paths = [Path(s).resolve() for s in sources]
    newest_src_mtime = max(p.stat().st_mtime for p in src_paths)

    uid = os.geteuid() if hasattr(os, "geteuid") else 0
    root_dir = Path(os.environ.get("FOPD_EXT_CACHE_DIR", f"/tmp/fopd_verl_ext_{uid}"))
    build_dir = root_dir / name
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = root_dir / f"{name}.lock"

    with open(lock_path, "w", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            so_path = _find_cached_so(build_dir, name)
            if so_path is not None and so_path.stat().st_mtime >= newest_src_mtime:
                spec = importlib.util.spec_from_file_location(name, str(so_path))
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[name] = mod
                    spec.loader.exec_module(mod)
                    _LOADED_EXTENSIONS[name] = mod
                    return mod

            from torch.utils.cpp_extension import load

            cuda_flags = ["-O3", "--expt-relaxed-constexpr", "-gencode=arch=compute_90a,code=sm_90a"]
            if extra_cuda_cflags:
                cuda_flags.extend(extra_cuda_cflags)
            c_flags = ["-O3", "-std=c++17"]
            if extra_cflags:
                c_flags.extend(extra_cflags)
            ld_flags = list(extra_ldflags) if extra_ldflags else []
            inc_paths = list(extra_include_paths) if extra_include_paths else []

            mod = load(
                name=name,
                sources=[str(p) for p in src_paths],
                extra_cflags=c_flags,
                extra_cuda_cflags=cuda_flags,
                extra_ldflags=ld_flags,
                extra_include_paths=inc_paths,
                build_directory=str(build_dir),
                verbose=os.environ.get("FOPD_EXT_VERBOSE") == "1",
            )
            _LOADED_EXTENSIONS[name] = mod
            return mod
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


def get_fused_lm_head_ext() -> ModuleType:
    global _EXT_P1
    if _EXT_P1 is None:
        _EXT_P1 = load_sm90_cuda_extension(
            name="verl_fopd_fused_lm_head_topk",
            sources=[_CSRC_DIR / "fused_lm_head_topk.cu"],
            extra_include_paths=_default_cutlass_include_paths(),
            extra_ldflags=["-lcuda"],
        )
    return _EXT_P1


def get_teacher_64sm_bf16_ext() -> ModuleType:
    global _EXT_P3B
    if _EXT_P3B is None:
        _EXT_P3B = load_sm90_cuda_extension(
            name="verl_fopd_cutlass_bf16_teacher",
            sources=[_CSRC_DIR / "cutlass_bf16_teacher.cu"],
            extra_include_paths=_default_cutlass_include_paths(),
            extra_ldflags=["-lcuda"],
        )
    return _EXT_P3B


# =============================================================================
# Phase 1: Stage-7 Fused lm_head + Online FP32 LSE + TopK-64 + Decode TopK
# =============================================================================
class FusedLmHeadWorkspace:
    """Reusable per-device workspace buffers to avoid per-step allocator churn."""

    def __init__(self, device: torch.device, max_m: int = 2048, max_v_chunk: int = 32768):
        self.device = device
        flat_elems = max(max_m * 8192, 1024 * 16384, 256 * max_v_chunk)
        self.logits_flat_buf = torch.empty(flat_elems, dtype=torch.bfloat16, device=device)
        self.running_max_buf = torch.empty(max_m, dtype=torch.float32, device=device)
        self.running_sum_buf = torch.empty(max_m, dtype=torch.float32, device=device)
        self.top_vals_buf = torch.empty((max_m, 64), dtype=torch.float32, device=device)
        self.top_ids_buf = torch.empty((max_m, 64), dtype=torch.int32, device=device)
        self.target_logits_buf = torch.empty(max_m, dtype=torch.float32, device=device)
        self._mask_key: tuple[int, int, tuple[int, ...]] | None = None
        self._banned_bitmask: torch.Tensor | None = None

    def get_banned_bitmask(self, full_vocab_size: int, banned_token_ids: tuple[int, ...]) -> torch.Tensor | None:
        if not banned_token_ids:
            return None
        key = (full_vocab_size, len(banned_token_ids), banned_token_ids)
        if self._mask_key != key:
            n_words = (full_vocab_size + 31) // 32
            words = np.zeros(n_words, dtype=np.uint32)
            for tid in banned_token_ids:
                if 0 <= tid < full_vocab_size:
                    words[tid >> 5] |= np.uint32(1 << (tid & 31))
            self._banned_bitmask = torch.from_numpy(words.view(np.int32)).to(device=self.device, non_blocking=True)
            self._mask_key = key
        return self._banned_bitmask


def extract_model_logit_mask(model: Any, full_vocab_size: int) -> tuple[int, tuple[int, ...]]:
    """Inspect ``model.compute_logits`` (including ``monkey_patch_compute_logits`` closure) for OOV/banned masks."""
    eff_vocab = full_vocab_size
    banned: list[int] = []

    explicit_v = getattr(model, "_verl_effective_vocab_size", None)
    if explicit_v is not None:
        eff_vocab = min(eff_vocab, int(explicit_v))
    explicit_b = getattr(model, "_verl_banned_token_ids", None)
    if explicit_b:
        banned.extend(int(x) for x in explicit_b)

    compute_fn = getattr(model, "compute_logits", None)
    raw_fn = getattr(compute_fn, "__func__", compute_fn)
    code = getattr(raw_fn, "__code__", None)
    closure = getattr(raw_fn, "__closure__", None)
    if code is not None and closure is not None:
        for var_name, cell in zip(code.co_freevars, closure):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if var_name == "vocab_size" and isinstance(val, int) and 0 < val <= full_vocab_size:
                eff_vocab = min(eff_vocab, val)
            elif var_name == "banned_token_ids" and val:
                banned.extend(int(x) for x in val)

    banned_tuple = tuple(sorted({x for x in banned if 0 <= x < eff_vocab}))
    return eff_vocab, banned_tuple


def fused_lm_head_online_topk(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    target_ids: torch.Tensor | None = None,
    logits_indices: torch.Tensor | None = None,
    k_prompt: int = 64,
    k_decode: int = 64,
    effective_vocab_size: int = 0,
    banned_token_ids: tuple[int, ...] = (),
    v_chunk: int = 0,
    workspace: FusedLmHeadWorkspace | None = None,
) -> dict[str, torch.Tensor | None]:
    """Functional entry point for SM90 fused ``lm_head`` + Online FP32 LSE + TopK-64."""
    ext = get_fused_lm_head_ext()
    if workspace is None:
        workspace = FusedLmHeadWorkspace(hidden_states.device, max_m=max(hidden_states.shape[0], 16))
    full_v = weight.shape[0]
    eff_v = effective_vocab_size if 0 < effective_vocab_size <= full_v else full_v
    banned_mask = workspace.get_banned_bitmask(full_v, banned_token_ids)
    if v_chunk <= 0:
        v_chunk = int(os.environ.get("FOPD_LM_HEAD_V_CHUNK", "0"))

    (
        prompt_ids,
        prompt_lps,
        prompt_ranks,
        sampled_ids,
        dec_ids,
        dec_lps,
        dec_ranks,
    ) = ext.fused_lm_head_topk_forward(
        hidden_states,
        weight,
        target_ids,
        logits_indices,
        banned_mask,
        int(eff_v),
        int(k_prompt),
        int(k_decode),
        int(v_chunk),
        workspace.logits_flat_buf,
        workspace.running_max_buf,
        workspace.running_sum_buf,
        workspace.top_vals_buf,
        workspace.top_ids_buf,
        workspace.target_logits_buf,
    )
    return {
        "prompt_token_ids": prompt_ids if (k_prompt >= 0 and target_ids is not None) else None,
        "prompt_logprobs": prompt_lps if (k_prompt >= 0 and target_ids is not None) else None,
        "prompt_ranks": prompt_ranks if (k_prompt >= 0 and target_ids is not None) else None,
        "sampled_token_ids": sampled_ids if logits_indices is not None else None,
        "decode_token_ids": dec_ids if (k_decode >= 0 and logits_indices is not None) else None,
        "decode_logprobs": dec_lps if (k_decode >= 0 and logits_indices is not None) else None,
        "decode_ranks": dec_ranks if (k_decode >= 0 and logits_indices is not None) else None,
    }


def _can_use_fused_stage7_v2(
    runner: Any,
    hidden_states: torch.Tensor,
    input_batch: Any,
    grammar_output: Any,
    *,
    tp_world_size: int | None = None,
    no_logprobs_sentinel: int = -1,
) -> tuple[bool, Any]:
    if not getattr(runner, "is_last_pp_rank", False):
        return False, None
    max_m_env = int(os.environ.get("FOPD_LM_HEAD_MAX_M", "0"))
    if max_m_env > 0 and int(input_batch.num_tokens) > max_m_env:
        return False, None
    if grammar_output is not None or input_batch.num_draft_tokens != 0:
        return False, None
    if getattr(runner, "rejection_sampler", None) is not None:
        return False, None
    sampler = getattr(runner, "sampler", None)
    plp_worker = getattr(runner, "prompt_logprobs_worker", None)
    if sampler is None or plp_worker is None or getattr(sampler, "compute_nans", False):
        return False, None

    model = getattr(runner, "model", None)
    lm_head = getattr(model, "lm_head", None)
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or getattr(lm_head, "bias", None) is not None
    ):
        return False, None
    if hidden_states.dtype != torch.bfloat16 or hidden_states.ndim != 2:
        return False, None

    logits_proc = getattr(model, "logits_processor", None)
    if logits_proc is not None:
        if getattr(logits_proc, "scale", 1.0) != 1.0 or getattr(logits_proc, "soft_cap", None) is not None:
            return False, None

    if tp_world_size is None:
        from vllm.distributed import get_tp_group

        tp_world_size = get_tp_group().world_size
    if tp_world_size != 1:
        return False, None

    idx_mapping_np = input_batch.idx_mapping_np
    if sampler.logprob_token_ids_state.max_num_token_ids(idx_mapping_np) > 0:
        return False, None

    max_dec_lp = int(sampler.sampling_states.max_num_logprobs(idx_mapping_np))
    if max_dec_lp != no_logprobs_sentinel and max_dec_lp > 64:
        return False, None

    needs_plp = plp_worker.uses_prompt_logprobs[idx_mapping_np]
    prompt_lens_all = runner.req_states.prompt_len.np
    prompt_lens = prompt_lens_all[idx_mapping_np]
    computed_prefill = input_batch.num_computed_prefill_tokens_np
    includes_prompt = computed_prefill < prompt_lens
    resumed_after_prompt = prompt_lens < input_batch.prefill_len_np
    active_plp = needs_plp & includes_prompt & ~resumed_after_prompt
    if np.any(active_plp):
        req_plp = plp_worker.num_prompt_logprobs[idx_mapping_np][active_plp]
        if np.any(req_plp < 0) or int(req_plp.max()) > 64:
            return False, None
        max_plp = int(req_plp.max())
    else:
        max_plp = -1

    max_new = runner.req_states.max_seq_len[idx_mapping_np] - prompt_lens
    all_single_token = bool(np.all(max_new <= 1))
    temps_np = getattr(getattr(sampler.sampling_states, "temperature", None), "np", None)
    if temps_np is not None:
        req_temps = temps_np[idx_mapping_np]
        all_greedy = bool(np.all(req_temps == 0.0))
        all_unit_temp = bool(np.all((req_temps == 1.0) | (req_temps == 0.0)))
    else:
        all_greedy = False
        all_unit_temp = all_single_token

    if not ((all_single_token and all_unit_temp) or all_greedy):
        return False, None

    if input_batch.logits_indices.numel() != input_batch.num_reqs:
        return False, None

    return True, (weight, active_plp, max_plp, max_dec_lp, prompt_lens)


def install_teacher_fused_lm_head_v2(model_runner_module: Any) -> None:
    """Monkey-patch vLLM V2 ``GPUModelRunner.sample_tokens`` on Teacher workers."""
    if not is_teacher_green_process():
        return

    runner_cls = getattr(model_runner_module, "GPUModelRunner", None)
    if runner_cls is None or getattr(runner_cls, "_fopd_phase1_patched", False):
        return

    from vllm.v1.outputs import LogprobsTensors
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.prompt_logprob import get_prompt_logprobs_token_ids
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

    orig_sample_tokens = runner_cls.sample_tokens
    orig_sample = runner_cls.sample
    logged = {"done": False}

    @torch.inference_mode()
    def _patched_sample_tokens(self, grammar_output):
        state = self.execute_model_state
        if state is None or not self.is_last_pp_rank:
            return orig_sample_tokens(self, grammar_output)

        ok, meta = _can_use_fused_stage7_v2(
            self,
            state.hidden_states,
            state.input_batch,
            grammar_output,
            no_logprobs_sentinel=NO_LOGPROBS,
        )
        if not ok:
            return orig_sample_tokens(self, grammar_output)

        weight, active_plp, max_plp, max_dec_lp, prompt_lens = meta
        input_batch = state.input_batch
        hidden_states = state.hidden_states
        num_tokens = int(input_batch.num_tokens)

        ws = getattr(self, "_fopd_lm_head_ws", None)
        if ws is None:
            ws = FusedLmHeadWorkspace(self.device, max_m=max(2048, num_tokens))
            self._fopd_lm_head_ws = ws

        eff_vocab, banned_ids = extract_model_logit_mask(self.model, weight.shape[0])

        target_ids = None
        if max_plp >= 0:
            target_ids = get_prompt_logprobs_token_ids(
                num_tokens,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.all_token_ids.gpu,
            )

        k_decode = int(max_dec_lp) if max_dec_lp != NO_LOGPROBS else -1
        x_slice = hidden_states[:num_tokens]
        if not x_slice.is_contiguous():
            x_slice = x_slice.contiguous()

        res = fused_lm_head_online_topk(
            x_slice,
            weight,
            target_ids=target_ids,
            logits_indices=input_batch.logits_indices,
            k_prompt=max_plp,
            k_decode=k_decode,
            effective_vocab_size=eff_vocab,
            banned_token_ids=banned_ids,
            workspace=ws,
        )

        if not logged["done"]:
            logged["done"] = True
            logger.warning(
                "fopd_phase1_lm_head: pid %s active on Stage 7 (M=%s, reqs=%s, V=%s, eff_V=%s, banned=%s)",
                os.getpid(),
                num_tokens,
                input_batch.num_reqs,
                weight.shape[0],
                eff_vocab,
                len(banned_ids),
            )

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            self.req_states.prefill_len.gpu,
        )
        dec_lp_tensors = None
        if k_decode >= 0:
            dec_lp_tensors = LogprobsTensors(
                logprob_token_ids=res["decode_token_ids"],
                logprobs=res["decode_logprobs"],
                selected_token_ranks=res["decode_ranks"],
                cu_num_generated_tokens=None,
            )
        cached_sampler_output = SamplerOutput(
            sampled_token_ids=res["sampled_token_ids"],
            logprobs_tensors=dec_lp_tensors,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        )

        prompt_logprobs_dict: dict[str, LogprobsTensors] = {}
        if max_plp >= 0:
            plp_worker = self.prompt_logprobs_worker
            idx_mapping_np = input_batch.idx_mapping_np
            num_prompt_logprobs_arr = plp_worker.num_prompt_logprobs[idx_mapping_np]
            computed_prefill = input_batch.num_computed_prefill_tokens_np
            pos_after_step = computed_prefill + input_batch.num_scheduled_tokens
            is_prompt_chunked = pos_after_step < prompt_lens
            query_start_loc_np = input_batch.query_start_loc_np

            p_ids = res["prompt_token_ids"]
            p_lps = res["prompt_logprobs"]
            p_ranks = res["prompt_ranks"]

            for i, req_id in enumerate(input_batch.req_ids):
                if not active_plp[i]:
                    continue
                req_is_chunked = bool(is_prompt_chunked[i])
                req_k = int(num_prompt_logprobs_arr[i])
                start_idx = int(query_start_loc_np[i])
                end_idx = int(query_start_loc_np[i + 1])
                if not req_is_chunked:
                    end_idx -= 1
                width = req_k + 1
                lp_obj = (
                    None
                    if start_idx >= end_idx
                    else LogprobsTensors(
                        logprob_token_ids=p_ids[start_idx:end_idx, :width],
                        logprobs=p_lps[start_idx:end_idx, :width],
                        selected_token_ranks=p_ranks[start_idx:end_idx],
                    )
                )
                plp_list = plp_worker.in_progress_prompt_logprobs[req_id]
                if lp_obj is not None and (req_is_chunked or plp_list):
                    plp_list.append(lp_obj)
                if req_is_chunked:
                    continue
                if plp_list:
                    lp_obj = LogprobsTensors(
                        logprob_token_ids=torch.cat([x.logprob_token_ids for x in plp_list]),
                        logprobs=torch.cat([x.logprobs for x in plp_list]),
                        selected_token_ranks=torch.cat([x.selected_token_ranks for x in plp_list]),
                    )
                    plp_list.clear()
                if lp_obj is not None:
                    prompt_logprobs_dict[req_id] = lp_obj

        orig_plp_fn = self.prompt_logprobs_worker.compute_prompt_logprobs
        self.sample = lambda *_a, **_kw: (cached_sampler_output, num_sampled, num_rejected)
        self.prompt_logprobs_worker.compute_prompt_logprobs = lambda *_a, **_kw: prompt_logprobs_dict
        try:
            return orig_sample_tokens(self, grammar_output)
        finally:
            self.sample = orig_sample.__get__(self, type(self))
            self.prompt_logprobs_worker.compute_prompt_logprobs = orig_plp_fn

    runner_cls.sample_tokens = _patched_sample_tokens
    runner_cls._fopd_phase1_patched = True


# =============================================================================
# Phase 3B: 64-SM Persistent BF16 Linear (Gate 1 <= 4% speed redline at M >= 1792)
# =============================================================================
def should_skip_p3b_on_pp_rank(
    *,
    skip_last_pp: bool,
    pp_world_size: int,
    is_last_rank: bool,
) -> bool:
    """Skip ``p3b`` on multi-stage PP last rank so Stage-7 pipeline bottleneck is not inflated."""
    return bool(skip_last_pp and pp_world_size > 1 and is_last_rank)


def install_teacher_64sm_bf16_linear(linear_mod: Any) -> None:
    """Monkey-patch ``UnquantizedLinearMethod.apply`` on Teacher workers for ``M >= FOPD_P3B_LINEAR_MIN_M``."""
    if not is_teacher_green_process():
        return

    linear_min_m = int(os.environ.get("FOPD_P3B_LINEAR_MIN_M", "1792"))
    if linear_min_m <= 0:
        return

    cls = getattr(linear_mod, "UnquantizedLinearMethod", None)
    if cls is None or getattr(cls, "_fopd_p3b_lin_patched", False):
        return

    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    green_sms = int(os.environ.get("VERL_GREEN_SMS", "64"))
    skip_last_pp = os.environ.get("FOPD_P3B_SKIP_LAST_PP", "1") == "1"
    pp_state = {"checked": False, "skip": False}

    def _skip_rank() -> bool:
        if not skip_last_pp:
            return False
        if not pp_state["checked"]:
            try:
                from vllm.distributed import get_pp_group

                ppg = get_pp_group()
                pp_state["skip"] = should_skip_p3b_on_pp_rank(
                    skip_last_pp=skip_last_pp,
                    pp_world_size=int(ppg.world_size),
                    is_last_rank=bool(ppg.is_last_rank),
                )
                pp_state["checked"] = True
            except Exception:
                return False
        return pp_state["skip"]

    orig_apply = cls.apply
    logged = {"done": False}

    def _apply_p3b(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        w = getattr(layer, "weight", None)
        m_tokens = x.shape[0] if x.ndim == 2 else (x.numel() // x.shape[-1])
        if (
            bias is None
            and m_tokens >= linear_min_m
            and not _skip_rank()
            and not isinstance(layer, ParallelLMHead)
            and getattr(layer, "_fopd_w8a16_pack", None) is None
            and isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and w.is_contiguous()
            and (w.shape[0] % 256) == 0
            and (w.shape[1] % 64) == 0
            and w.shape[0] <= 51200
        ):
            ext = get_teacher_64sm_bf16_ext()
            if not logged["done"]:
                logged["done"] = True
                logger.warning(
                    "fopd_phase3b_bf16_linear: pid %s active (M=%s, w=%s)",
                    os.getpid(),
                    m_tokens,
                    tuple(w.shape),
                )
            return ext.teacher_64sm_bf16_linear_forward(x, w, green_sms)
        return orig_apply(self, layer, x, bias)

    cls.apply = _apply_p3b
    cls._fopd_p3b_lin_patched = True


def install_teacher_fused_kernels_from_env() -> set[str]:
    """Install opt-in Teacher fused kernel patches requested by ``FOPD_FUSED_KERNEL``.

    Returns the set of installed feature names (empty when disabled or in Student workers).
    """
    flags = parse_fused_kernel_flags()
    if not flags or not is_teacher_green_process():
        return set()

    installed: set[str] = set()
    if "p1" in flags or "lm_head" in flags or "all" in flags:
        with contextlib.suppress(ImportError):
            import vllm.v1.worker.gpu.model_runner as v2_runner_mod

            install_teacher_fused_lm_head_v2(v2_runner_mod)
            installed.add("p1")

    if "p3b" in flags or "cutlass_bf16" in flags or "all" in flags:
        with contextlib.suppress(ImportError):
            import vllm.model_executor.layers.linear as linear_mod

            install_teacher_64sm_bf16_linear(linear_mod)
            installed.add("p3b")

    return installed
