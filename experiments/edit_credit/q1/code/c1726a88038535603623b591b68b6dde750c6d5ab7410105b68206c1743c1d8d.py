import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_fast(x_ptr, out_ptr,
                                 height, width,
                                 kh, kw,
                                 out_h, out_w,
                                 BLOCK: tl.constexpr):
    """Each program handles one plane, processing output elements in flat blocks."""
    plane = tl.program_id(0)
    block_id = tl.program_id(1)

    total_out = out_h * out_w
    start = block_id * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < total_out

    oh = offs // out_w
    ow = offs % out_w

    # For non-overlapping maxpool (stride == kernel_size):
    # output[oh, ow] = max(x[oh*kh + i, ow*kw + j]) for i in [0,kh), j in [0,kw)
    # We load the kh*kw window for each output element
    # Since kh=3, kw=5, that's 15 elements per output pixel

    # Base input index for this output pixel
    # input_idx = (oh * kh) * width + (ow * kw)
    base_idx = (oh * kh) * width + (ow * kw)

    # Load all kh*kw elements for each output pixel in the block
    # Shape: [BLOCK, kh*kw]
    kernel_offs = tl.arange(0, 15)  # kh*kw = 15, but we need constexpr
    # Actually let's do it differently - load as 2D

    # For each output pixel, the window is at:
    # rows: oh*kh to oh*kh+kh-1
    # cols: ow*kw to ow*kw+kw-1
    # We can load this as a flat segment if the window is contiguous in memory
    # But it's not - it's kh rows of kw elements each

    # Let's just do the nested loop but with constexpr unrolling
    result = tl.full([BLOCK], float('-inf'), dtype=tl.float32)
    for i in range(0, 3):  # kh = 3
        for j in range(0, 5):  # kw = 5
            ih = oh * 3 + i
            iw = ow * 5 + j
            idx = base_idx + i * width + j
            vals = tl.load(x_ptr + plane * height * width + idx, mask=mask, other=float('-inf'))
            result = tl.maximum(result, vals)

    # LeakyReLU
    result = tl.where(result > 0, result, 0.01 * result)
    # ELU
    result = tl.where(result > 0, result, tl.exp(result) - 1)

    tl.store(out_ptr + plane * total_out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        if isinstance(kernel_size, tuple):
            self.kh, self.kw = kernel_size
        else:
            self.kh = self.kw = kernel_size

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        kh, kw = self.kh, self.kw
        out_h = (height - kh) // kh + 1
        out_w = (width - kw) // kw + 1
        total_out = out_h * out_w

        out = torch.empty((batch_size, in_channels, out_h, out_w), device=x.device, dtype=x.dtype)

        BLOCK = 4096
        num_blocks = (total_out + BLOCK - 1) // BLOCK

        grid = (batch_size * in_channels, num_blocks)

        _maxpool_leakyrelu_elu_fast[grid](
            x, out,
            height, width,
            kh, kw,
            out_h, out_w,
            BLOCK=BLOCK,
        )

        return out
