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
    # segment 0: out[:, :x_c, :] = x / divisor
    # segment 1: out[:, x_c : x_c+t1_c, :] = tensor1 broadcast
    # segment 2: out[:, x_c+t1_c : channels, :] = tensor2 broadcast
    pid_h = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = tl.program_id(2)

    h_start = pid_h * BLOCK_H
    h_off = h_start + tl.arange(0, BLOCK_H)
    h_mask = h_off < hw

    c_start = pid_c * BLOCK_C
    c_off = c_start + tl.arange(0, BLOCK_C)
    c_mask = c_off < channels

    # segment 0: channels < x_c -> load from x / divisor
    seg0_mask = (c_off < x_c) & c_mask
    x_vals = tl.load(x_ptr + (b * x_c + c_off) * hw + h_off,
                     mask=seg0_mask[:, None] & h_mask[None, :], other=0.0)
    tl.store(out_ptr + (b * channels + c_off) * hw + h_off,
             x_vals / divisor, mask=seg0_mask[:, None] & h_mask[None, :])

    # segment 1: x_c <= c < x_c + t1_c -> load from t1
    t1_c_idx = c_off - x_c
    seg1_mask = (c_off >= x_c) & (c_off < x_c + t1_c) & c_mask
    t1_vals = tl.load(t1_ptr + t1_c_idx, mask=seg1_mask, other=0.0)
    tl.store(out_ptr + (b * channels + c_off) * hw + h_off,
             t1_vals[:, None], mask=seg1_mask[:, None] & h_mask[None, :])

    # segment 2: x_c + t1_c <= c < channels -> load from t2
    t2_c_idx = c_off - x_c - t1_c
    seg2_mask = (c_off >= x_c + t1_c) & c_mask
    t2_vals = tl.load(t2_ptr + t2_c_idx, mask=seg2_mask, other=0.0)
    tl.store(out_ptr + (b * channels + c_off) * hw + h_off,
             t2_vals[:, None], mask=seg2_mask[:, None] & h_mask[None, :])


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
