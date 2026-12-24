import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stdsin_dim0_kernel(Xp, Op, M, C, CB: tl.constexpr):
    # Contiguous row-major (M, C); reduction axis is dim 0 (length M), stride C.
    # One program per column j; fp32 fused-math unbiased sample std then sin:
    # std = sqrt((E[x^2]-E[x]^2) * M/(M-1)); out[j] = sin(std).
    j = tl.program_id(0)
    base = Xp + j
    s1 = tl.zeros((CB,), dtype=tl.float32)
    s2 = tl.zeros((CB,), dtype=tl.float32)
    for r in range(0, M, CB):
        offs = r + tl.arange(0, CB)
        v = tl.load(base + offs * C, mask=(offs < M), other=0.0)
        s1 += v
        s2 += v * v
    mean = tl.sum(s1) / M
    var = tl.sum(s2) / M - mean * mean
    std = tl.sqrt(var * (M / (M - 1)))
    tl.store(Op + j, tl.sin(std))


class ModelNew(nn.Module):
    def __init__(self, dim=0):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        M = x.shape[0]
        C = x.shape[1]
        out = torch.empty(C, dtype=x.dtype, device=x.device)
        _stdsin_dim0_kernel[(C,)](x, out, M, C, CB=64)
        return out
