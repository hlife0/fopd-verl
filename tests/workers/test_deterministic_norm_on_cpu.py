import importlib.util
import sys
import types
from pathlib import Path

import torch


def test_fixed_residual_preserves_fp32_sum_and_inplace_contract(monkeypatch):
    envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT=True)
    calls = []

    class RMSNorm:
        variance_size_override = None
        variance_epsilon = 1e-6
        weight = torch.tensor([0.75, 1.25, 0.5, 1.0], dtype=torch.bfloat16)

        def forward_cuda(self, x, residual=None):
            calls.append(residual)
            return x

    def invariant(x, weight, eps):
        assert x.dtype == weight.dtype == torch.float32
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight

    modules = {
        "vllm": types.SimpleNamespace(envs=envs),
        "vllm.model_executor.layers.batch_invariant": types.SimpleNamespace(rms_norm_batch_invariant=invariant),
        "vllm.model_executor.layers.layernorm": types.SimpleNamespace(RMSNorm=RMSNorm),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parents[2] / "verl/utils/vllm/deterministic_norm.py"
    spec = importlib.util.spec_from_file_location("tested_deterministic_norm", path)
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    implementation.install()
    installed = RMSNorm.forward_cuda
    implementation.install()
    assert RMSNorm.forward_cuda is installed

    norm = RMSNorm()
    x = torch.tensor([[0.25, 2.0, -1.5, 3.0], [1.0, -2.0, 4.0, 0.5]], dtype=torch.bfloat16)
    residual = torch.tensor([[1.0, 0.01, 2.0, -3.0], [0.003, 1.0, -0.25, 2.0]], dtype=torch.bfloat16)
    summed = x.float() + residual.float()
    expected = invariant(summed, norm.weight.float(), norm.variance_epsilon).to(x.dtype)
    x_pointer, residual_pointer = x.data_ptr(), residual.data_ptr()
    out, updated = norm.forward_cuda(x, residual)
    assert out.data_ptr() == x_pointer and updated.data_ptr() == residual_pointer
    assert torch.equal(out, expected)
    assert torch.equal(updated, summed.to(residual.dtype))
    assert not calls
    assert norm.forward_cuda(x) is x
    envs.VLLM_BATCH_INVARIANT = False
    assert norm.forward_cuda(x, residual) is x
    assert len(calls) == 2
