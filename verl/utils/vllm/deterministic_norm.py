"""Fixed-order residual normalization for explicit vLLM batch invariance."""


def install():
    import torch
    from vllm import envs
    from vllm.model_executor.layers.batch_invariant import rms_norm_batch_invariant
    from vllm.model_executor.layers.layernorm import RMSNorm

    if getattr(RMSNorm, "_verl_fixed_residual", False):
        return
    original = RMSNorm.forward_cuda

    def forward_cuda(self, x, residual=None):
        if residual is None or not envs.VLLM_BATCH_INVARIANT:
            return original(self, x, residual)
        assert self.variance_size_override is None, "Batch invariance does not support variance_size_override"
        # The fused CUDA path can choose different reduction layouts for
        # different row counts. Keep the sum in FP32 through normalization,
        # then retain the original in-place BF16/FP16 residual contract.
        summed = x.to(torch.float32) + residual.to(torch.float32)
        normalized = rms_norm_batch_invariant(summed, self.weight.data.to(torch.float32), self.variance_epsilon)
        x.copy_(normalized)
        residual.copy_(summed)
        return x, residual

    RMSNorm.forward_cuda = forward_cuda
    RMSNorm._verl_fixed_residual = True
