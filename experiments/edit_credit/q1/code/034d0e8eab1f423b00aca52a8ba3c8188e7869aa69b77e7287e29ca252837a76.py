import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_nan_to_num_kernel(
    x_ptr,
    out_ptr,
    B, H, W,
    axis,
    D,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    # row index within the flattened (B*H*W) set of rows
    row = pid
    # de-interleave row into (b, h, w)
    w = row % W
    t = row // W
    h = t % H
    b = t // H

    # base offset of this row's D contiguous elements
    if axis == 0:
        base = b * D + h * W + w
    elif axis == 1:
        base = b * H * W + h * W + w
    elif axis == 2:
        base = b * H * W + h * W + w
    else:
        base = b * H * W + h * W + w

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D
    vals = tl.load(x_ptr + base + offs, mask=mask, other=float("inf"))

    # stable ascending argsort: rank of each position = count of earlier
    # positions with strictly smaller value (ties keep earlier index first).
    # For D <= 32 the O(D^2) pairwise loop is cheap and exact.
    rank = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
    for j in tl.static_range(BLOCK_SIZE):
        vj = tl.load(x_ptr + base + j, mask=(j < D), other=float("inf"))
        # earlier positions i < j with vals[i] < vj
        earlier = (offs < j) & (vals < vj)
        rank += tl.sum(earlier.to(tl.int32))

    tl.store(out_ptr + base + offs, rank, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, sort_axis):
        super().__init__()
        self.input_dim = input_dim
        self.sort_axis = sort_axis

    def forward(self, x):
        x = x.contiguous()
        B, H, W = x.shape
        D = x.shape[self.sort_axis]
        out = torch.empty_like(x, dtype=torch.int64)
        rows = B * H * W
        BLOCK_SIZE = triton.next_power_of_2(max(D, 1))
        _argsort_nan_to_num_kernel[(rows,)](
            x, out, B, H, W, self.sort_axis, D, BLOCK_SIZE=BLOCK_SIZE
        )
        # torch.argsort returns int64; nan_to_num on an integer tensor is a no-op.
        out = torch.nan_to_num(out)
        return out
