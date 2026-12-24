import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(x_ptr, out_ptr,
                                   batch, channels, height, width,
                                   kh, kw,
                                   BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    # Each program handles one (batch, channel) plane tile of the output
    n_out_h = height - kh + 1
    n_out_w = width - kw + 1

    plane = tl.program_id(0)  # batch * channels + channel
    tile_id = tl.program_id(1)

    # output tile grid
    out_h_tiles = tl.cdiv(n_out_h, BLOCK_H)
    tile_h = tile_id // out_h_tiles
    tile_w = tile_id % out_h_tiles

    bh = tile_h * BLOCK_H
    bw = tile_w * BLOCK_W

    # output element indices
    oh = bh + tl.arange(0, BLOCK_H)
    ow = bw + tl.arange(0, BLOCK_W)

    # load the full pooling window: for each output pixel (oh, ow),
    # we need max over x[oh:oh+kh, ow:ow+kw]
    # We load a (BLOCK_H + kh - 1) x (BLOCK_W + kw - 1) region
    # and compute the max pool via sliding window

    # Load input region with padding
    # input rows: bh .. bh + BLOCK_H + kh - 2
    # input cols: bw .. bw + BLOCK_W + kw - 2
    in_h = bh + tl.arange(0, BLOCK_H + kh - 1)
    in_w = bw + tl.arange(0, BLOCK_W + kw - 1)

    # bounds for input
    in_h_mask = in_h < height
    in_w_mask = in_w < width

    # load input block: (BLOCK_H + kh - 1) x (BLOCK_W + kw - 1)
    # x is (batch, channels, height, width)
    x_base = x_ptr + plane * height * width
    inp = tl.load(x_base + in_h[:, None] * width + in_w[None, :],
                  mask=in_h_mask[:, None] & in_w_mask[None, :],
                  other=float('-inf'))

    # Compute max pool: for each output (i, j), max over inp[i:i+kh, j:j+kw]
    # We do this by iterating over the kernel window
    result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)
    for kh_i in range(kh):
        for kw_j in range(kw):
            # extract sub-block
            sub = tl.load(x_base + (in_h + kh_i)[:, None] * width + (in_w + kw_j)[None, :],
                          mask=(in_h + kh_i)[:, None] < height & (in_w + kw_j)[None, :] < width,
                          other=float('-inf'))
            # sub is (BLOCK_H + kh - 1) x (BLOCK_W + kw - 1)
            # we need the (BLOCK_H, BLOCK_W) portion starting at (0,0)
            # Actually we need to extract the right sub-block
            # Let's use a different approach: load exactly the needed region

    # Simpler approach: directly compute max pool by loading the exact window
    # For each output pixel, load the kh x kw window and take max
    # This is done element-by-element which is slow but correct

    # Better: use the loaded inp and compute via shifting
    # For output (i,j), the window is inp[i:i+kh, j:j+kw]
    # We can compute this by taking min over shifts

    # Actually, let's just do it directly with a loop over kernel elements
    # Load the full needed input region
    # Input region: rows [bh, bh + BLOCK_H + kh - 2], cols [bw, bw + BLOCK_W + kw - 2]
    # Size: (BLOCK_H + kh - 1) x (BLOCK_W + kw - 1)

    # For each (di, dj) in kernel, the contribution is inp[di:di+BLOCK_H, dj:dj+BLOCK_W]
    # We need to extract these sub-blocks from inp

    # Since we can't easily slice in Triton, let's reload for each kernel position
    # but with the exact (BLOCK_H, BLOCK_W) size
    result = tl.full([BLOCK_H, BLOCK_W], float('-inf'), dtype=tl.float32)
    for di in range(kh):
        for dj in range(kw):
            row_idx = bh + di + tl.arange(0, BLOCK_H)
            col_idx = bw + dj + tl.arange(0, BLOCK_W)
            mask = (row_idx < height)[:, None] & (col_idx < width)[None, :]
            val = tl.load(x_base + row_idx[:, None] * width + col_idx[None, :],
                          mask=mask, other=float('-inf'))
            result = tl.maximum(result, val)

    # Apply LeakyReLU (default negative_slope=0.01)
    result = tl.where(result > 0, result, 0.01 * result)

    # Apply ELU (default alpha=1.0)
    # ELU(x) = x if x > 0, alpha * exp(x) - alpha if x <= 0
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    # Store output
    out_h_mask = oh < n_out_h
    out_w_mask = ow < n_out_w
    out_base = out_ptr + plane * n_out_h * n_out_w
    tl.store(out_base + oh[:, None] * n_out_w + ow[None, :], result,
             mask=out_h_mask[:, None] & out_w_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = kernel_size[0]
            self.kw = kernel_size[1]
        else:
            self.kh = kernel_size
            self.kw = kernel_size

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        n_out_h = height - self.kh + 1
        n_out_w = width - self.kw + 1
        out = torch.empty((batch, channels, n_out_h, n_out_w), device=x.device, dtype=x.dtype)

        BLOCK_H = 32
        BLOCK_W = 32
        out_h_tiles = tl.cdiv(n_out_h, BLOCK_H)
        out_w_tiles = tl.cdiv(n_out_w, BLOCK_W)
        grid = (batch * channels, out_h_tiles * out_w_tiles)

        _maxpool_leakyrelu_elu_kernel[grid](
            x, out,
            batch, channels, height, width,
            self.kh, self.kw,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
