import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   batch_size, in_channels, height, width,
                                   kh, kw,
                                   BLOCK: tl.constexpr):
    # each program handles one (batch, channel) output plane
    plane = tl.program_id(0)
    b = plane // in_channels
    c = plane % in_channels

    out_h = height - kh + 1
    out_w = width - kw + 1

    # input base for this (b, c)
    x_base = x_ptr + (b * in_channels + c) * height * width

    # iterate over output rows
    for oh in range(0, out_h):
        # load the kh x kw window: for each of kh rows, load kw elements
        # we process output columns in blocks of BLOCK
        for ow0 in range(0, out_w, BLOCK):
            ow = ow0 + tl.program_id(1) * BLOCK  # not used; single block per row-chunk
            # Actually let's do: program_id(1) indexes column blocks
            pass

    # Simpler approach: each program does one (b,c), loop over all output pixels
    # But that's too slow. Let's use a 2D grid.


@triton.jit
def _maxpool_leakyrelu_elu_kernel_v2(x_ptr, out_ptr,
                                     height, width,
                                     kh, kw,
                                     BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Grid: (batch * in_channels * num_h_blocks * num_w_blocks)
    # Each program computes a BLOCK_H x BLOCK_W tile of the output
    pid = tl.program_id(0)

    # We'll use a 2D grid instead: (batch * in_channels, num_h_blocks * num_w_blocks)
    # Actually let's just use a flat grid and compute indices
    # For simplicity, use grid = (batch * in_channels * cdiv(out_h, BLOCK_H) * cdiv(out_w, BLOCK_W),)
    # But that's complex. Let's use a 3D grid.

    # Actually, let's use a simpler approach:
    # Grid: (batch * in_channels, cdiv(out_h, BLOCK_H) * cdiv(out_w, BLOCK_W))
    # pid(0) = b * in_channels + c
    # pid(1) = tile index in the output spatial dimension

    plane = tl.program_id(0)
    tile_id = tl.program_id(1)

    out_h = height - kh + 1
    out_w = width - kw + 1
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)

    tile_h = tile_id // num_w_blocks
    tile_w = tile_id % num_w_blocks

    # Output tile coordinates
    oh_start = tile_h * BLOCK_H
    ow_start = tile_w * BLOCK_W

    # Output tile indices
    oh = oh_start + tl.arange(0, BLOCK_H)
    ow = ow_start + tl.arange(0, BLOCK_W)

    # Masks for output bounds
    oh_mask = oh < out_h
    ow_mask = ow < out_w
    out_mask = oh_mask[:, None] & ow_mask[None, :]

    # For each output pixel (oh, ow), we need max over kh x kw window
    # Input coordinates: x[b, c, oh + i, ow + j] for i in [0, kh), j in [0, kw)
    # We'll iterate over the kernel dimensions

    # Load input window and compute max
    # For each (i, j) in kernel, load x[b, c, oh+i, ow+j]
    # We need to find the max over all (i, j)

    # Initialize max to -inf
    result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)

    for i in range(0, kh):
        for j in range(0, kw):
            # Input coordinates
            ih = oh + i
            iw = ow + j
            # Load from input
            # x is shaped (batch, in_channels, height, width)
            # We need x[plane, ih, iw] but plane = b * in_channels + c
            # Actually x_ptr is flattened, so offset = (b * in_channels + c) * height * width + ih * width + iw
            # But we don't have b and c separately here. Let's pass them.
            # Actually, we can compute: the base offset for this plane is plane * height * width
            # Then add ih * width + iw
            idx = ih[:, None] * width + iw[None, :]
            # Mask: ih should be in [0, height), iw in [0, width)
            # Since oh is in [0, out_h) and i is in [0, kh), ih = oh + i is in [0, out_h + kh - 1] = [0, height]
            # Similarly for iw
            in_mask = (ih[:, None] < height) & (iw[None, :] < width) & out_mask
            vals = tl.load(x_ptr + plane * height * width + idx, mask=in_mask, other=float('-inf'))
            result = tl.maximum(result, vals)

    # Apply LeakyReLU: x if x > 0 else 0.01 * x
    result = tl.where(result > 0, result, 0.01 * result)

    # Apply ELU: x if x > 0 else exp(x) - 1
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store to output
    out_idx = oh[:, None] * out_w + ow[None, :]
    tl.store(out_ptr + plane * out_h * out_w + out_idx, result, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kernel_size
        out_h = height - kh + 1
        out_w = width - kw + 1

        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        num_h_blocks = (out_h + BLOCK_H - 1) // BLOCK_H
        num_w_blocks = (out_w + BLOCK_W - 1) // BLOCK_W

        grid = (batch_size * in_channels, num_h_blocks * num_w_blocks)

        _maxpool_leakyrelu_elu_kernel_v2[grid](
            x, out,
            height, width,
            kh, kw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )

        return out
