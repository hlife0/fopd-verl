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
"""CPU + SM90 GPU unit tests for default-off Teacher fused CUDA kernels."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from verl.experimental.teacher_loop.teacher_fused_kernels import (
    FusedLmHeadWorkspace,
    _can_use_fused_stage7_v2,
    extract_model_logit_mask,
    fused_lm_head_online_topk,
    get_teacher_64sm_bf16_ext,
    install_teacher_fused_kernels_from_env,
    is_teacher_green_process,
    parse_fused_kernel_flags,
    should_skip_p3b_on_pp_rank,
)


# =============================================================================
# 1. CPU Tests (default-off behavior, role isolation, closure mask & guards)
# =============================================================================
def test_default_env_is_strictly_off(monkeypatch):
    monkeypatch.delenv("FOPD_FUSED_KERNEL", raising=False)
    monkeypatch.delenv("VERL_GREEN_SMS", raising=False)
    assert parse_fused_kernel_flags() == set()
    for val in ("", "0", "off", "OFF", "none", "false"):
        assert parse_fused_kernel_flags(val) == set()
    assert install_teacher_fused_kernels_from_env() == set()


def test_parse_fused_kernel_flags_variants():
    assert parse_fused_kernel_flags("p1+p3b") == {"p1", "p3b"}
    assert parse_fused_kernel_flags(" lm_head ; cutlass_bf16 ") == {"lm_head", "cutlass_bf16"}


def test_role_isolation_requires_positive_verl_green_sms(monkeypatch):
    monkeypatch.setenv("FOPD_FUSED_KERNEL", "p1+p3b")
    for bad in ("", "0", "-4", "invalid"):
        monkeypatch.setenv("VERL_GREEN_SMS", bad)
        assert not is_teacher_green_process()
        assert install_teacher_fused_kernels_from_env() == set()

    monkeypatch.setenv("VERL_GREEN_SMS", "64")
    assert is_teacher_green_process()


def test_extract_model_logit_mask_from_closure_and_attributes():
    class DummyModel:
        def compute_logits(self, h):
            return h

    model = DummyModel()
    assert extract_model_logit_mask(model, 151936) == (151936, ())

    # Replicate monkey_patch_compute_logits closure structure
    vocab_size = 151669
    banned_token_ids = [151655, 100, 151800, 100, -1]
    orig = model.compute_logits

    def patched(self, *args, **kwargs):
        logits = orig(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        if banned_token_ids:
            logits[..., banned_token_ids] = float("-inf")
        return logits

    model.compute_logits = MethodType(patched, model)
    eff_v, banned = extract_model_logit_mask(model, 151936)
    assert eff_v == 151669
    assert banned == (100, 151655)


def _make_mock_v2_runner(*, num_tokens: int = 512, is_last_pp: bool = True, max_dec_lp: int = 64, temp: float = 1.0):
    weight = torch.zeros((1024, 64), dtype=torch.bfloat16)
    hidden = torch.zeros((2048, 64), dtype=torch.bfloat16)
    idx_map = np.array([0, 1], dtype=np.int32)
    input_batch = SimpleNamespace(
        num_tokens=num_tokens,
        num_reqs=2,
        num_draft_tokens=0,
        idx_mapping_np=idx_map,
        num_computed_prefill_tokens_np=np.array([0, 0], dtype=np.int32),
        prefill_len_np=np.array([256, 256], dtype=np.int32),
        logits_indices=torch.tensor([255, 511], dtype=torch.int32),
    )
    sampler = SimpleNamespace(
        compute_nans=False,
        logprob_token_ids_state=SimpleNamespace(max_num_token_ids=lambda _m: 0),
        sampling_states=SimpleNamespace(
            max_num_logprobs=lambda _m: max_dec_lp,
            temperature=SimpleNamespace(np=np.array([temp, temp], dtype=np.float32)),
        ),
    )
    plp_worker = SimpleNamespace(
        uses_prompt_logprobs=np.array([True, True]),
        num_prompt_logprobs=np.array([64, 64], dtype=np.int32),
    )
    req_states = SimpleNamespace(
        prompt_len=SimpleNamespace(np=np.array([256, 256], dtype=np.int32)),
        max_seq_len=np.array([257, 257], dtype=np.int32),
    )
    runner = SimpleNamespace(
        is_last_pp_rank=is_last_pp,
        rejection_sampler=None,
        sampler=sampler,
        prompt_logprobs_worker=plp_worker,
        req_states=req_states,
        model=SimpleNamespace(lm_head=SimpleNamespace(weight=weight, bias=None), logits_processor=None),
    )
    return runner, hidden, input_batch


def test_can_use_fused_stage7_v2_guards(monkeypatch):
    monkeypatch.delenv("FOPD_LM_HEAD_MAX_M", raising=False)
    runner, hidden, batch = _make_mock_v2_runner(num_tokens=1024)
    ok, meta = _can_use_fused_stage7_v2(runner, hidden, batch, None, tp_world_size=1)
    assert ok and meta is not None

    # Non-last PP rank rejected
    r_mid, h, b = _make_mock_v2_runner(num_tokens=1024, is_last_pp=False)
    assert not _can_use_fused_stage7_v2(r_mid, h, b, None, tp_world_size=1)[0]

    # TP > 1 rejected
    assert not _can_use_fused_stage7_v2(runner, hidden, batch, None, tp_world_size=2)[0]

    # FOPD_LM_HEAD_MAX_M bottleneck guard respected on input_batch.num_tokens (even when hidden is 2048-padded)
    monkeypatch.setenv("FOPD_LM_HEAD_MAX_M", "1536")
    assert _can_use_fused_stage7_v2(runner, hidden, batch, None, tp_world_size=1)[0]
    r_big, h_big, b_big = _make_mock_v2_runner(num_tokens=2048)
    assert not _can_use_fused_stage7_v2(r_big, h_big, b_big, None, tp_world_size=1)[0]

    # Top-k > 64 rejected
    monkeypatch.delenv("FOPD_LM_HEAD_MAX_M", raising=False)
    r_k128, h_k, b_k = _make_mock_v2_runner(max_dec_lp=128)
    assert not _can_use_fused_stage7_v2(r_k128, h_k, b_k, None, tp_world_size=1)[0]


def test_p3b_skip_last_pp_guard():
    assert not should_skip_p3b_on_pp_rank(skip_last_pp=True, pp_world_size=1, is_last_rank=True)
    assert not should_skip_p3b_on_pp_rank(skip_last_pp=True, pp_world_size=8, is_last_rank=False)
    assert should_skip_p3b_on_pp_rank(skip_last_pp=True, pp_world_size=8, is_last_rank=True)
    assert not should_skip_p3b_on_pp_rank(skip_last_pp=False, pp_world_size=8, is_last_rank=True)


# =============================================================================
# 2. SM90 Hopper GPU Tests (skipped on CPU-only or pre-SM90 hosts)
# =============================================================================
_HAS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)


@pytest.mark.skipif(not _HAS_SM90, reason="Requires SM90 Hopper GPU")
def test_sm90_fused_lm_head_online_topk_accuracy_and_masks():
    torch.manual_seed(123)
    H = 256
    V = 2048
    eff_v = 1997
    banned = (5, 77, 1024)
    weight = (torch.randn((V, H), device="cuda", dtype=torch.bfloat16) / (H**0.5)).contiguous()

    # 1. Exact tie-breaking + OOV/banned mask test
    x_zero = torch.zeros((4, H), device="cuda", dtype=torch.bfloat16)
    tgt_tie = torch.tensor([0, 5, 1996, 1998], device="cuda", dtype=torch.int64)
    idx_tie = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    res_tie = fused_lm_head_online_topk(
        x_zero,
        weight,
        target_ids=tgt_tie,
        logits_indices=idx_tie,
        k_prompt=64,
        k_decode=64,
        effective_vocab_size=eff_v,
        banned_token_ids=banned,
    )
    expected_valid = [i for i in range(eff_v) if i not in banned][:64]
    assert res_tie["prompt_token_ids"][0, 1:].tolist() == expected_valid
    assert torch.isneginf(res_tie["prompt_logprobs"][1, 0])  # banned target -> -inf
    assert torch.isneginf(res_tie["prompt_logprobs"][3, 0])  # OOV target -> -inf

    # 2. Numerical accuracy across M in {1, 16, 128, 512}
    ws = FusedLmHeadWorkspace(torch.device("cuda"), max_m=512)
    for M in (1, 16, 128, 512):
        x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16)
        tgt = torch.randint(0, eff_v, (M,), device="cuda", dtype=torch.int64)
        for b in banned:
            tgt[tgt == b] = 0
        dec_idx = torch.tensor([0, M - 1], device="cuda", dtype=torch.int32)

        logits_ref = (x.float() @ weight.float().T)
        logits_ref[:, eff_v:] = float("-inf")
        for b in banned:
            logits_ref[:, b] = float("-inf")
        lps_ref = F.log_softmax(logits_ref, dim=-1)
        tgt_lp_ref = lps_ref.gather(1, tgt.unsqueeze(1)).squeeze(1)
        top64_lp_ref, top64_id_ref = torch.topk(lps_ref, k=64, dim=-1, largest=True, sorted=True)

        res = fused_lm_head_online_topk(
            x,
            weight,
            target_ids=tgt,
            logits_indices=dec_idx,
            k_prompt=64,
            k_decode=64,
            effective_vocab_size=eff_v,
            banned_token_ids=banned,
            workspace=ws,
        )
        rel_tgt = ((res["prompt_logprobs"][:, 0] - tgt_lp_ref).norm() / (tgt_lp_ref.norm() + 1e-12)).item()
        rel_top = ((res["prompt_logprobs"][:, 1:] - top64_lp_ref).norm() / (top64_lp_ref.norm() + 1e-12)).item()
        assert rel_tgt <= 4e-3, f"M={M} rel_tgt={rel_tgt}"
        assert rel_top <= 4e-3, f"M={M} rel_top={rel_top}"
        assert (res["sampled_token_ids"].squeeze(-1) == top64_id_ref[dec_idx.long(), 0]).all()


@pytest.mark.skipif(not _HAS_SM90, reason="Requires SM90 Hopper GPU")
def test_sm90_teacher_64sm_bf16_linear_and_swiglu_accuracy():
    torch.manual_seed(456)
    ext = get_teacher_64sm_bf16_ext()
    K = 256
    N = 512
    w_lin = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) / (K**0.5)).contiguous()
    w_gu = (torch.randn((2 * N, K), device="cuda", dtype=torch.bfloat16) / (K**0.5)).contiguous()

    for M in (1, 16, 128, 333, 512):
        x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
        ref_lin = x.float() @ w_lin.float().T
        out_lin = ext.teacher_64sm_bf16_linear_forward(x, w_lin, 64)
        rel_lin = ((out_lin.float() - ref_lin).abs().max() / ref_lin.abs().max()).item()
        assert rel_lin <= 4e-3, f"M={M} linear rel_err={rel_lin}"

        gu = x.float() @ w_gu.float().T
        ref_swi = F.silu(gu[:, :N]) * gu[:, N:]
        out_swi = ext.teacher_64sm_bf16_dual_swiglu_forward(x, w_gu, 64)
        rel_swi = ((out_swi.float() - ref_swi).abs().max() / ref_swi.abs().max()).item()
        assert rel_swi <= 4e-3, f"M={M} swiglu rel_err={rel_swi}"

    # Verify 3D tensor shape preservation
    x_3d = torch.randn((3, 17, K), device="cuda", dtype=torch.bfloat16)
    out_3d = ext.teacher_64sm_bf16_linear_forward(x_3d, w_lin, 64)
    assert out_3d.shape == (3, 17, N)
