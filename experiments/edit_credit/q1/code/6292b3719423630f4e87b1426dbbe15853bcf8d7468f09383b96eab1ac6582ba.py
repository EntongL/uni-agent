import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(X, Out, N, R, BLOCK_N: tl.constexpr):
    col = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + offs_n * N + col, mask=mask, other=float('inf'))
    for k in range(N):
        m = mask & (x != float('inf'))
        a = tl.min(tl.where(m, x, float('inf')))
        x = tl.where(m & (x == a), float('inf'), x)
        base = k * R
        for rep in range(R):
            tl.store(Out + (base + rep) * N + col, a)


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
