import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    y = tl.load(y_ptr + offs, mask=mask)
    # silu(z) = z / (1 + exp(-z))
    silu = y / (1.0 + tl.exp(-y))
    # expm1(silu) = exp(silu) - 1
    out = silu - 1.0 + tl.exp(silu)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        N = self.linear.weight.shape[0]
        # GEMM in torch (same params as reference -> identical y); keep silu+expm1 in Triton.
        y = torch.addmm(self.linear.bias, x, self.linear.weight.t())
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        numel = M * N
        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
