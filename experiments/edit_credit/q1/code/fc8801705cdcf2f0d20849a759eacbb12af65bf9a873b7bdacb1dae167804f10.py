import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nonzero_sigmoid_rows_kernel(X, Y, B, C, H, W, use_sigmoid, BLOCK_W: tl.constexpr):
    """
    x shape: (B, C, H, W)
    nonzero(x) gives (N, 4) indices.
    x[nz[:,0], nz[:,1], nz[:,2]] selects rows (b,c,h, :) for each nonzero (b,c,h) triple.
    Then sigmoid is applied to those selected rows and written back.
    Net effect: for each (b,c,h) row that contains at least one nonzero element,
    the entire row gets sigmoid applied. Rows with all zeros stay unchanged.
    """
    pid_bch = tl.program_id(0)
    # Each program handles one (b, c, h) row
    b = pid_bch // (C * H)
    ch_rem = pid_bch % (C * H)
    c = ch_rem // H
    h = ch_rem % H

    # Load the entire row of width W
    w_offsets = tl.arange(0, BLOCK_W)
    w_mask = w_offsets < W

    base_offset = (b * C + c) * H * W + h * W
    x_row = tl.load(X + base_offset + w_offsets, mask=w_mask)

    if use_sigmoid:
        # Check if any element in this row is non-zero
        any_nonzero = tl.max(tl.where(x_row != 0, 1, 0), axis=0)
        if any_nonzero == 1:
            result = tl.sigmoid(x_row)
        else:
            result = x_row
    else:
        result = x_row

    tl.store(Y + base_offset + w_offsets, result, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, use_sigmoid: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_sigmoid = use_sigmoid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        total_rows = B * C * H
        # Next power of 2 for W
        BLOCK_W = triton.next_power_of_2(W)
        grid = (total_rows,)
        _nonzero_sigmoid_rows_kernel[grid](x, out, B, C, H, W, self.use_sigmoid, BLOCK_W=BLOCK_W)
        return out
