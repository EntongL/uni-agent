import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor, channels, batch, x_c, t1_c, hw,
    BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr,
):
    # 3D grid: pid0 over hw tiles, pid1 over channel tiles, pid2 over batch
    # out: [batch, channels, hw]
    pid_h = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2)

    h_off = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_off < hw

    c_off = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_off < channels

    # 2D index: [BLOCK_C, BLOCK_H]
    # out index: (b * channels + c) * hw + h
    out_idx = (b * channels + c_off)[:, None] * hw + h_off[None, :]
    x_idx = (b * x_c + c_off)[:, None] * hw + h_off[None, :]
    mask2d = c_mask[:, None] & h_mask[None, :]

    # segment 0: c < x_c -> x / divisor
    seg0 = (c_off < x_c) & c_mask
    x_vals = tl.load(x_ptr + x_idx, mask=seg0[:, None] & h_mask[None, :], other=0.0)
    tl.store(out_ptr + out_idx, x_vals / divisor, mask=seg0[:, None] & h_mask[None, :])

    # segment 1: x_c <= c < x_c + t1_c -> t1 broadcast
    t1_idx = c_off - x_c
    seg1 = (c_off >= x_c) & (c_off < x_c + t1_c) & c_mask
    t1_vals = tl.load(t1_ptr + t1_idx, mask=seg1, other=0.0)
    tl.store(out_ptr + out_idx, t1_vals[:, None], mask=seg1[:, None] & h_mask[None, :])

    # segment 2: c >= x_c + t1_c -> t2 broadcast
    t2_idx = c_off - x_c - t1_c
    seg2 = (c_off >= x_c + t1_c) & c_mask
    t2_vals = tl.load(t2_ptr + t2_idx, mask=seg2, other=0.0)
    tl.store(out_ptr + out_idx, t2_vals[:, None], mask=seg2[:, None] & h_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, x_c, *spatial = x.shape
        hw = 1
        for s in spatial:
            hw *= s
        t1_c = self.tensor1.shape[0]
        out = torch.empty((batch, self.channels, *spatial), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(batch, x_c, hw)
        out_flat = out.reshape(batch, self.channels, hw)
        t1_flat = self.tensor1.reshape(-1)
        t2_flat = self.tensor2.reshape(-1)
        BLOCK_H = 256
        BLOCK_C = 64
        grid_h = (hw + BLOCK_H - 1) // BLOCK_H
        grid_c = (self.channels + BLOCK_C - 1) // BLOCK_C
        grid = (grid_h, grid_c, batch)
        _div_cat_kernel[grid](
            x_flat, t1_flat, t2_flat, out_flat,
            self.divisor, self.channels, batch, x_c, t1_c, hw,
            BLOCK_H=BLOCK_H, BLOCK_C=BLOCK_C,
        )
        return out
