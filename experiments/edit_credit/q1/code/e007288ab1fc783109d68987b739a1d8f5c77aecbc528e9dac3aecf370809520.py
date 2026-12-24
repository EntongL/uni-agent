import torch
import triton
import triton.language as tl


@triton.jit
def _sort_repeat_kernel(X, Out, N, W, R, BLOCK_W: tl.constexpr):
    # pid covers all output rows (N*R); output row r holds the (r // R)-th
    # ascending-sorted value across the original 2048 rows, for each column.
    r = tl.program_id(0)
    orig = r // R
    offs_w = tl.arange(0, BLOCK_W)
    mask_w = offs_w < W
    x = tl.load(X + orig * W + offs_w, mask=mask_w, other=float('-inf'))
    for k in range(orig + 1):
        idx = tl.max(tl.where(x > float('-inf'), offs_w, 0), axis=0)
        val = tl.max(tl.where(offs_w == idx, x, float('-inf')), axis=0)
        x = tl.where(offs_w == idx, float('-inf'), x)
        tl.store(Out + r * W + offs_w, val, mask=mask_w)


class ModelNew(torch.nn.Module):
    def __init__(self, repeat_interleave_dimensions):
        super().__init__()
        self.repeat_interleave_dimensions = repeat_interleave_dimensions

    def forward(self, x):
        x = x.contiguous()
        N, W = x.shape
        R = self.repeat_interleave_dimensions
        out = torch.empty((N * R, W), device=x.device, dtype=x.dtype)
        _sort_repeat_kernel[(N * R,)](x, out, N, W, R, BLOCK_W=128)
        return out
