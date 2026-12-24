import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(
    lin_ptr, out_ptr,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    z = tl.load(lin_ptr + offs, mask=mask)
    s = tl.sigmoid(z)
    z = z * s
    r = tl.exp(z) - 1.0
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.in_features
        numel = M * N
        # Replicate nn.Linear: fp32 addmm_ over bf16 operands, in-place into x.
        lin = x
        torch.addmm_(lin, self.linear.weight.t(), self.linear.bias)
        out = torch.empty((M, N), dtype=lin.dtype, device=lin.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](lin, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
