import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, channels, hw, batch_size, HW_TILE: tl.constexpr):
    batch_idx = tl.program_id(0)
    if batch_idx >= batch_size:
        return
    best_val = tl.full([HW_TILE], float('-inf'), dtype=tl.float32)
    best_idx = tl.zeros([HW_TILE], dtype=tl.int64)

    for c in range(channels):
        for hw_offset in range(0, hw, HW_TILE):
            hw_idx = hw_offset + tl.arange(0, HW_TILE)
            mask = hw_idx < hw
            vals = tl.load(x_ptr + batch_idx * channels * hw + c * hw + hw_idx, mask=mask, other=float('-inf'))
            silu_vals = vals * tl.sigmoid(vals)
            better = silu_vals > best_val
            best_val = tl.where(better, silu_vals, best_val)
            best_idx = tl.where(better, c, best_idx)

    for hw_offset in range(0, hw, HW_TILE):
        hw_idx = hw_offset + tl.arange(0, HW_TILE)
        mask = hw_idx < hw
        tl.store(out_ptr + batch_idx * hw + hw_idx, best_idx, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        x = x.contiguous()
        batch_size, channels, height, width = x.shape
        hw = height * width
        out = torch.empty((batch_size, height, width), device=x.device, dtype=torch.int64)
        _silu_argmax_kernel[(batch_size,)](x, out, channels, hw, batch_size, HW_TILE=128)
        return out
