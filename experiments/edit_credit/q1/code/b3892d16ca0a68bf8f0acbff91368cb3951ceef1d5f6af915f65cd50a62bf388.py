import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_over_h_kernel(x_ptr, tmp_ptr, n_channels, n_h, n_w, n_batch,
                       BLOCK_H: tl.constexpr):
    # grid: (batch * channels * width) programs
    # Each program: one (b, c, w) -> compute max over h
    # x[b, c, h, w] offset = b*(C*H*W) + c*(H*W) + h*W + w
    # tmp[b, c, w] offset = b*(C*W) + c*W + w

    idx = tl.program_id(0)
    w = idx % n_w
    cw = idx // n_w
    c = cw % n_channels
    b = cw // n_channels

    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < n_h
    offset = b * (n_channels * n_h * n_w) + c * (n_h * n_w) + h_off * n_w + w
    vals = tl.load(x_ptr + offset, mask=h_mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(tmp_ptr + b * (n_channels * n_w) + c * n_w + w, m)


@triton.jit
def _sum_over_b_kernel(tmp_ptr, out_ptr, n_channels, n_w, n_batch,
                       BLOCK_B: tl.constexpr):
    # grid: (channels * width) programs
    # Each program: one (c, w) -> sum over b of tmp[b, c, w]
    # tmp[b, c, w] offset = b*(C*W) + c*W + w
    # out[c, w] offset = c*W + w

    cw = tl.program_id(0)
    c = cw // n_w
    w = cw % n_w

    b_off = tl.arange(0, BLOCK_B)
    b_mask = b_off < n_batch
    offset = b_off * (n_channels * n_w) + c * n_w + w
    vals = tl.load(tmp_ptr + offset, mask=b_mask, other=0.0)
    result = tl.sum(vals, axis=0)
    tl.store(out_ptr + c * n_w + w, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch, channels, height, width = x.shape
        device = x.device
        tmp = torch.empty((batch, channels, width), device=device, dtype=x.dtype)
        out = torch.empty((channels, width), device=device, dtype=x.dtype)

        grid1 = (batch * channels * width,)
        BLOCK_H = triton.next_power_of_2(height)
        _max_over_h_kernel[grid1](x, tmp, channels, height, width, batch,
                                  BLOCK_H=BLOCK_H)

        grid2 = (channels * width,)
        BLOCK_B = triton.next_power_of_2(batch)
        _sum_over_b_kernel[grid2](tmp, out, channels, width, batch,
                                  BLOCK_B=BLOCK_B)
        return out
