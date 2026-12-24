import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_repeat_interleave_kernel(
    x_ptr, out_ptr,
    batch, channels, height, width,
    dim, repeats,
    BLOCK: tl.constexpr,
):
    # x shape: [batch, channels, height, width]
    # sum over dim -> result shape depends on dim
    # then repeat_interleave along the (single) remaining axis by `repeats`
    #
    # For this episode dim=1 (channels). After sum over channels:
    #   y shape: [batch, height, width]
    # repeat_interleave(y, repeats) on a 3D tensor repeats along the last dim
    #   out shape: [batch, height, width * repeats]
    #
    # General handling: compute the summed tensor y, then write out with
    # repeat_interleave semantics along the last axis.

    # We handle the general case by computing y = sum(x, dim) elementwise,
    # then out is repeat_interleave of y along its last dimension.

    # Determine y shape (rank 3 after removing one dim from rank 4)
    # y dims:
    if dim == 0:
        # y: [channels, height, width]
        y0 = channels
        y1 = height
        y2 = width
    elif dim == 1:
        # y: [batch, height, width]
        y0 = batch
        y1 = height
        y2 = width
    elif dim == 2:
        # y: [batch, channels, width]
        y0 = batch
        y1 = channels
        y2 = width
    else:
        # y: [batch, channels, height]
        y0 = batch
        y1 = channels
        y2 = height

    # out shape: [y0, y1, y2 * repeats]
    # Each output element out[i, j, k] where k in [0, y2*repeats)
    #   maps to y[i, j, k // repeats]
    # We launch a grid over the flattened output.

    out_last = y2 * repeats
    total = y0 * y1 * out_last

    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total

    # decompose flat output index
    k = offs % out_last
    rem = offs // out_last
    j = rem % y1
    i = rem // y1

    src_last = k // repeats

    # Now gather y[i, j, src_last] = sum over dim of x
    # Compute the sum by looping over the reduced dimension.
    if dim == 0:
        # y[i,j,sl] = sum over batch of x[b, i, j, sl]
        acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for b in range(batch):
            v = tl.load(x_ptr + ((b * channels + i) * height + j) * width + src_last,
                        mask=mask, other=0.0)
            acc += v
    elif dim == 1:
        # y[i,j,sl] = sum over channels of x[i, c, j, sl]
        acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for c in range(channels):
            v = tl.load(x_ptr + ((i * channels + c) * height + j) * width + src_last,
                        mask=mask, other=0.0)
            acc += v
    elif dim == 2:
        # y[i,j,sl] = sum over height of x[i, j, h, sl]
        acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for h in range(height):
            v = tl.load(x_ptr + ((i * channels + j) * height + h) * width + src_last,
                        mask=mask, other=0.0)
            acc += v
    else:
        # y[i,j,sl] = sum over width of x[i, j, h, w]
        acc = tl.zeros([BLOCK], dtype=x_ptr.dtype.element_ty)
        for w in range(width):
            v = tl.load(x_ptr + ((i * channels + j) * height + src_last) * width + w,
                        mask=mask, other=0.0)
            acc += v

    tl.store(out_ptr + offs, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, repeats):
        super().__init__()
        self.dim = dim
        self.repeats = repeats

    def forward(self, x):
        batch, channels, height, width = x.shape
        dim = self.dim
        repeats = self.repeats

        if dim == 0:
            y0, y1, y2 = channels, height, width
        elif dim == 1:
            y0, y1, y2 = batch, height, width
        elif dim == 2:
            y0, y1, y2 = batch, channels, width
        else:
            y0, y1, y2 = batch, channels, height

        out_last = y2 * repeats
        total = y0 * y1 * out_last

        out = torch.empty((y0, y1, out_last), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _sum_repeat_interleave_kernel[grid](
            x, out,
            batch, channels, height, width,
            dim, repeats,
            BLOCK=BLOCK,
        )
        return out
