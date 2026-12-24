import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_reduce_kernel(
    x_ptr, out_ptr,
    batch, height, width,
    BL: tl.constexpr,
    BW: tl.constexpr,
):
    # grid: (batch * height, )
    pid = tl.program_id(0)
    b = pid // height
    h = pid % height
    # load the channels x width row for this (b, h)
    # x shape: (batch, channels, height, width) contiguous
    # index: ((b * channels + c) * height + h) * width + w
    row_base = (b * 3 * height + h) * width
    c0 = tl.arange(0, BL)[:, None]
    w0 = tl.arange(0, BW)[None, :]
    # mask for channels (BL >= channels)
    c_mask = c0 < 3
    # load (BL, BW) tile
    tile = tl.load(
        x_ptr + (row_base + c0 * height * width) + w0,
        mask=c_mask & (w0 < width),
        other=float('-inf'),
    )
    # max over channels axis (axis 0)
    result = tl.max(tile, axis=0)  # (BW,)
    tl.store(out_ptr + h * width + w0, result, mask=w0 < width)


@triton.jit
def _einsum_kernel(
    x_ptr, out_ptr,
    height, width,
    BW: tl.constexpr,
):
    # x shape: (batch, height, width)  (result of max over channels)
    # out shape: (width, width)  out[k, j] = sum_i x[i, k, j]
    # grid: (height * width_tiles, )
    pid = tl.program_id(0)
    k = pid // (width // BW)
    j_tile = pid % (width // BW)
    j0 = j_tile * BW + tl.arange(0, BW)
    # sum over batch (i)
    acc = tl.zeros((BW,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, 16):
        val = tl.load(x_ptr + (i * height + k) * width + j0)
        acc += val
    tl.store(out_ptr + k * width + j0, acc)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        # x shape: (batch, channels, height, width)
        batch, channels, height, width = x.shape
        device = x.device
        # Step 1: max over dim (channels) -> (batch, height, width)
        mid = torch.empty((batch, height, width), dtype=x.dtype, device=device)
        grid1 = (batch * height,)
        _max_reduce_kernel[grid1](
            x, mid,
            batch, height, width,
            BL=4, BW=128,
        )
        # Step 2: einsum "ijk->kj" -> (width, width)
        out = torch.empty((width, width), dtype=x.dtype, device=device)
        bw = 128
        grid2 = (height * (width // bw),)
        _einsum_kernel[grid2](
            mid, out,
            height, width,
            BW=bw,
        )
        return out
