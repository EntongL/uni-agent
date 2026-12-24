import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(X, Out, N, R, BLOCK_N: tl.constexpr):
    col = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + offs_n * N + col, mask=mask, other=float('-inf'))
    idx = tl.max(tl.where(x > float('-inf'), offs_n, 0), axis=0)
    x = tl.where(offs_n == idx, float('-inf'), x)
    for k in range(N - 1, -1, -1):
        idx = tl.max(tl.where(x > float('-inf'), offs_n, 0), axis=0)
        val = tl.max(tl.where(offs_n == idx, x, float('-inf')), axis=0)
        x = tl.where(offs_n == idx, float('-inf'), x)
        base = k * R
        for rep in range(R):
            tl.store(Out + (base + rep) * N + col, val)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_repeat_kernel[(W,)](x, out, N, R, BLOCK_N=64)
        return out
