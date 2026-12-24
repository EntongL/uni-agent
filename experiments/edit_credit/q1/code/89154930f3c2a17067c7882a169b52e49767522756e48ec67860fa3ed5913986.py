import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_square_kernel(
    x_ptr, out_ptr,
    C, H, W,
    pad_h, pad_w,
    value,
    OUT_H, OUT_W,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    for group in range(pid, C * H, nprogs):
        c = group % C
        b = group // C

        x_base = (b * C + c) * H * W
        out_base = (b * C + c) * OUT_H * OUT_W

        for start in range(0, n_cols, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < n_cols

            h = offs // OUT_W
            w = offs % OUT_W

            hi = h - pad_h
            wi = w - pad_w

            in_mask = mask & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)

            xi = tl.load(x_ptr + x_base + hi * W + wi, mask=in_mask, other=0.0)
            xv = tl.where(in_mask, xi, value)

            # Compute the square in float32 to match the reference's fp32
            # reduction over the (possibly fp16) input, and write an fp32
            # result matching the reference output dtype.
            x32 = xv.to(tl.float32)
            res = x32 * x32

            tl.store(out_ptr + out_base + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        b, c, h, w = x.shape
        pad_h = self.pad_height
        pad_w = self.pad_width
        out_h = h + 2 * pad_h
        out_w = w + 2 * pad_w

        out = torch.empty((b, c, out_h, out_w), device=x.device, dtype=torch.float32)

        n_cols = out_h * out_w
        BLOCK_SIZE = 256
        grid = (256,)

        _pad_square_kernel[grid](
            x, out,
            c, h, w,
            pad_h, pad_w,
            self.value,
            out_h, out_w,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
