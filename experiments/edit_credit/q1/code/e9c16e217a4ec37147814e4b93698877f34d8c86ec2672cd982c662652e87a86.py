import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_cumsum_kernel(x_ptr, out_ptr, N, W, BLOCK_W: tl.constexpr):
    # Each program handles all columns (W) and processes rows sequentially
    # to compute inclusive cumsum along dim 0.
    offs_w = tl.arange(0, BLOCK_W)
    w_mask = offs_w < W
    running = tl.zeros([BLOCK_W], dtype=tl.float32)
    for n in range(0, N):
        row = x_ptr + n * W
        vals = tl.load(row + offs_w, mask=w_mask, other=0.0).to(tl.float32)
        vals = tl.floor(vals + 0.5)
        running += vals
        tl.store(out_ptr + n * W + offs_w, running.to(x_ptr.dtype.element_ty), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, W = x.shape
        BLOCK_W = triton.next_power_of_2(W)
        _round_cumsum_kernel[(1,)](x, out, N, W, BLOCK_W=BLOCK_W)
        return out
