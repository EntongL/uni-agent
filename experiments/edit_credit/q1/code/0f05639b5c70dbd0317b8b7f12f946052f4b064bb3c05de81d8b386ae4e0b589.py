import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_interleave_kernel(X, Out, N, W, R, BLOCK_N: tl.constexpr):
    col = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    colvals = tl.load(X + offs * W + col)
    for k in range(N):
        active = offs < (N - k)
        cand = tl.where(active, colvals, float("inf"))
        m = tl.min(cand)
        pos = tl.min(tl.where(cand == m, offs, N))
        colvals = tl.where(offs == pos, float("inf"), colvals)
        for rep in range(R):
            tl.store(Out + (k * R + rep) * W + col, m)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_repeat_interleave_kernel[(W,)](x, out, N, W, R, BLOCK_N=64)
        return out
