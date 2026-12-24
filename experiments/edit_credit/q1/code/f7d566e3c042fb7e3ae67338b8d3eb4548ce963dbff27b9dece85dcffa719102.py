import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import cuda as tlcuda


@triton.jit
def _round_cumsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr):
    col = tl.program_id(0)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for start in range(0, M, BLOCK_M):
        rows = start + tl.arange(0, BLOCK_M)
        mask = rows < M
        x = tl.load(X + rows * N + col, mask=mask, other=0.0)
        r = tlcuda.rint(x.to(tl.float32))
        acc += r
        tl.store(Out + rows * N + col, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_M = triton.next_power_of_2(M)
        _round_cumsum_kernel[(N,)](x, out, M, N, BLOCK_M=BLOCK_M)
        return out
