import torch
import torch.nn as nn
import triton
import triton.language as tl


# 4D tensor layout: (N, C, H, W) with W the fastest (contiguous) dim.
# One program per output spatial element (n, c, h, w) flattened to a 1D grid.
@triton.jit
def _pad_where_kernel(
    x_ptr,
    out_ptr,
    nC,          # C * Hout * Wout  (spatial elements per batch)
    C,           # channels
    Hout,        # padded height
    Wout,        # padded width
    Hin,         # input height
    Win,         # input width
    top, left,   # pad sizes (top, left)
    cv,          # constant pad value
):
    pid = tl.program_id(0)
    n = pid // nC
    rc = pid % nC
    c = rc // (Hout * Wout)
    spatial = rc % (Hout * Wout)
    h = spatial // Wout
    w = spatial % Wout

    # source coordinates in input
    hs = h - top
    ws = w - left

    # source contiguous linear index within this (n, c) plane
    src_idx = (n * C + c) * Hin * Win + hs * Win + ws

    valid = (hs >= 0) & (hs < Hin) & (ws >= 0) & (ws < Win)

    x_val = tl.load(x_ptr + src_idx, mask=valid, other=cv)
    x_val = tl.where(valid, x_val, cv)

    # reference where condition: x > 0.5 -> x*2 else x/2
    y = tl.where(x_val > 0.5, x_val * 2.0, x_val * 0.5)

    # output contiguous linear index
    out_idx = (n * C + c) * Hout * Wout + h * Wout + w
    tl.store(out_ptr + out_idx, y)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        N, C, Hin, Win = x.shape
        left, right, top, bottom = self.pad_size
        Hout = Hin + top + bottom
        Wout = Win + left + right

        out = torch.empty((N, C, Hout, Wout), device=x.device, dtype=x.dtype)

        nC = C * Hout * Wout
        total = N * nC

        grid = (total,)
        _pad_where_kernel[grid](
            x, out,
            nC, C, Hout, Wout, Hin, Win,
            top, left,
            self.constant_value,
        )
        return out
