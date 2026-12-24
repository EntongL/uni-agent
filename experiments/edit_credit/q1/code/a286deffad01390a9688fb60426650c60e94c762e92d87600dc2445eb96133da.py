import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor, channels, batch, x_c, x_hw,
    BLOCK: tl.constexpr,
):
    # x: [batch, x_c, hw]  (hw = product of spatial dims)
    # out: [batch, channels, hw]
    # segment 0: out[:, :x_c] = x / divisor
    # segment 1: out[:, x_c : x_c + t1_c] = tensor1 (broadcast over hw)
    # segment 2: out[:, x_c + t1_c : channels] = tensor2 (broadcast over hw)
    pid = tl.program_id(0)
    hw_total = x_hw
    # each program handles a chunk of (batch * hw) rows
    # We iterate over spatial positions and fill all channels for that position.
    # Use a fixed grid of 256 programs; loop with tl.num_programs(0).
    nprog = tl.num_programs(0)
    total_rows = batch * hw_total
    rows_per_prog = (total_rows + nprog - 1) // nprog
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, total_rows)
    for row in range(row_start, row_end):
        b = row // hw_total
        h = row % hw_total
        # segment 0: copy x / divisor
        for c in range(0, x_c, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < x_c
            vals = tl.load(x_ptr + b * x_c * hw_total + cols * hw_total + h, mask=mask)
            tl.store(out_ptr + b * channels * hw_total + cols * hw_total + h, vals / divisor, mask=mask)
        # segment 1: tensor1 broadcast
        t1_c = channels - x_c  # this is the full remaining; but we need t1 and t2 split
        # Actually tensor1_shape[0] and tensor2_shape[0] are each (channels - 64) = 0 here
        # but in general we need to know the split. Pass t1_c as a parameter.
        # For this specific case channels=64, x_c=64, so t1_c=0 and t2_c=0.
        # But let's handle the general case by passing t1_c.
        pass


@triton.jit
def _div_cat_kernel_v2(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    divisor, channels, batch, x_c, t1_c, hw,
    BLOCK: tl.constexpr,
):
    # out: [batch, channels, hw]
    # segment 0: out[:, :x_c] = x / divisor
    # segment 1: out[:, x_c : x_c+t1_c] = tensor1[:, c, 0, 0] broadcast
    # segment 2: out[:, x_c+t1_c : channels] = tensor2[:, c, 0, 0] broadcast
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total_rows = batch * hw
    rows_per_prog = (total_rows + nprog - 1) // nprog
    row_start = pid * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, total_rows)
    for row in range(row_start, row_end):
        b = row // hw
        h = row % hw
        # segment 0
        for c in range(0, x_c, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < x_c
            vals = tl.load(x_ptr + (b * x_c + cols) * hw + h, mask=mask)
            tl.store(out_ptr + (b * channels + cols) * hw + h, vals / divisor, mask=mask)
        # segment 1
        for c in range(0, t1_c, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < t1_c
            vals = tl.load(t1_ptr + cols)
            tl.store(out_ptr + (b * channels + x_c + cols) * hw + h, vals, mask=mask)
        # segment 2
        t2_c = channels - x_c - t1_c
        for c in range(0, t2_c, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < t2_c
            vals = tl.load(t2_ptr + cols)
            tl.store(out_ptr + (b * channels + x_c + t1_c + cols) * hw + h, vals, mask=mask)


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
        t2_c = self.tensor2.shape[0]
        out = torch.empty((batch, self.channels, *spatial), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(batch, x_c, hw)
        out_flat = out.reshape(batch, self.channels, hw)
        t1_flat = self.tensor1.reshape(-1)
        t2_flat = self.tensor2.reshape(-1)
        grid = (256,)
        _div_cat_kernel_v2[grid](
            x_flat, t1_flat, t2_flat, out_flat,
            self.divisor, self.channels, batch, x_c, t1_c, hw,
            BLOCK=64,
        )
        return out
