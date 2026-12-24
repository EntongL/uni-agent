import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _elu_hardshrink_kernel(
    Yp, Op,
    NUM_PROGRAMS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM_PROGRAMS * BLOCK_SIZE
    y = tl.load(Yp + offs, mask=mask, other=0.0)

    # ELU(x) = x (x>=0) else exp(x)-1
    e = tl.exp(y)
    y = tl.where(y >= 0, y, e - 1.0)

    # hardshrink(x, lambda=0.5) = x if |x|>0.5 else 0
    y = tl.where((y > 0.5) | (y < -0.5), y, 0.0)

    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        y = self.linear(x)                       # Linear GEMM (x@W^T + b)
        y = y.contiguous()
        out = torch.empty_like(y)

        numel = y.numel()
        BLOCK_SIZE = 256
        NUM_PROGRAMS = triton.cdiv(numel, BLOCK_SIZE)

        _elu_hardshrink_kernel[(NUM_PROGRAMS,)](
            y, out,
            NUM_PROGRAMS=NUM_PROGRAMS,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
