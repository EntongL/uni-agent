import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _inplace_row_sigmoid_kernel(X, B, C, H, W, use_sigmoid, BLOCK_W: tl.constexpr):
    """
    In-place: for each (b,c,h) row, if any element is nonzero, apply sigmoid to entire row.
    This mimics x[nz[:,0],nz[:,1],nz[:,2]] = sigmoid(x[nz[:,0],nz[:,1],nz[:,2]])
    """
    pid = tl.program_id(0)
    b = pid // (C * H)
    ch_rem = pid % (C * H)
    c = ch_rem // H
    h = ch_rem % H

    w_offsets = tl.arange(0, BLOCK_W)
    w_mask = w_offsets < W

    base_offset = (b * C + c) * H * W + h * W
    x_row = tl.load(X + base_offset + w_offsets, mask=w_mask)

    if use_sigmoid:
        # Check if any element in this row was originally nonzero
        # We need the ORIGINAL values, but we're doing in-place...
        # For a single pass: if any(x_row != 0), sigmoid the whole row
        any_nonzero = tl.max(tl.where(x_row != 0, 1, 0), axis=0)
        if any_nonzero == 1:
            result = tl.sigmoid(x_row)
        else:
            result = x_row
        tl.store(X + base_offset + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        total_rows = B * C * H
        BLOCK_W = triton.next_power_of_2(W)
        grid = (total_rows,)
        _inplace_row_sigmoid_kernel[grid](x, B, C, H, W, self.use_sigmoid, BLOCK_W=BLOCK_W)
        return x
