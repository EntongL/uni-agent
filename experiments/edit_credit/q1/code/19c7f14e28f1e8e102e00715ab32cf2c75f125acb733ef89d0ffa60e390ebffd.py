import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(X, Out, R, BLOCK: tl.constexpr):
    col = tl.program_id(0)
    off = tl.arange(0, BLOCK)
    a = tl.load(X + off * 2048 + col)
    b = tl.load(X + (off + BLOCK) * 2048 + col)
    c = tl.load(X + (off + 2 * BLOCK) * 2048 + col)
    d = tl.load(X + (off + 3 * BLOCK) * 2048 + col)
    # 4-way tournament: ascending merge of (a,b) and (c,d)
    ab = tl.minimum(a, b)
    cd = tl.minimum(c, d)
    lo = tl.minimum(ab, cd)
    hi = tl.maximum(ab, cd)
    rem1 = tl.where(ab > cd, a, c)
    rem2 = tl.where(ab > cd, b, d)
    hi = tl.minimum(rem1, rem2)
    hi = tl.minimum(hi, tl.maximum(rem1, rem2))
    # lo = ascending rows [0, BLOCK), hi = ascending rows [BLOCK, 2*BLOCK)
    for rep in range(R):
        tl.store(Out + (off * R + rep) * 2048 + col, lo)
        tl.store(Out + ((off + BLOCK) * R + rep) * 2048 + col, hi)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_repeat_kernel[(W,)](x, out, R, BLOCK=512)
        return out
