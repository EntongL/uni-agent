import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=Out.dtype.element_ty)
    for m in range(0, M):
        row = X + m * N
        vals = tl.load(row + cols)
        vals = tl.where(vals >= 0, tl.floor(vals + 0.5), tl.ceil(vals - 0.5))
        acc += vals
        tl.store(Out + m * N + cols, acc)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = max(1, min(N, 128))
        grid = (triton.cdiv(N, BLOCK_N),)
        _round_cumsum_kernel[grid](
            x, out, M, N,
            BLOCK_M=1, BLOCK_N=BLOCK_N,
            num_warps=4,
        )
        return out
