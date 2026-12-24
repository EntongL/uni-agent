import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, N,
                            BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    xptr = X + row * N
    optr = Out + row * N
    m = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        v = tl.load(xptr + idx, mask=mask, other=float('-inf')).to(tl.float32)
        m = tl.maximum(m, tl.max(v, axis=0))
    l = tl.zeros([1], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        v = tl.load(xptr + idx, mask=mask, other=float('-inf')).to(tl.float32)
        e = tl.exp(v - m)
        l = l + tl.sum(e, axis=0)
    inv = 1.0 / l
    for off in range(0, N, BLOCK_N):
        idx = off + tl.arange(0, BLOCK_N)
        mask = idx < N
        v = tl.load(xptr + idx, mask=mask, other=float('-inf')).to(tl.float32)
        r = tl.abs(1.0 - tl.exp(v - m) * inv)
        tl.store(optr + idx, r.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        n = shape[-1]
        rows = x.numel() // n
        grid = (rows,)
        _logsoftmax_abs_kernel[grid](x, out, n, BLOCK_N=256)
        return out
