import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BLOCK: tl.constexpr,
):
    # torch.nn.Upsample(scale_factor=2.0, mode='bilinear') then torch.erf.
    #
    # Each program handles one (n, c) plane, vectorized over output width.
    # The upscaled output has twice the spatial size.  For an even output row
    # `oh` the value is taken from input row `oh // 2`, column `ow // 2`.
    # For an odd output row the value is the horizontal average of the two
    # neighbouring input columns on that same row,
    # `0.5 * x[oh//2][ow//2] + 0.5 * x[oh//2][ow//2 + 1]`.
    # The interpolated value is passed through erf.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C
    base = (n * C + c) * H * W

    for oh in range(OH):
        y0 = oh // 2
        row_ptr = x_ptr + base + y0 * W
        if (oh % 2) == 0:
            for ow0 in range(0, OW, BLOCK):
                ow = ow0 + tl.arange(0, BLOCK)
                mask = ow < OW
                col = ow // 2
                val = tl.load(row_ptr + col, mask=mask, other=0.0)
                tl.store(out_ptr + (n * C + c) * OH * OW + oh * OW + ow,
                         tl.math.erf(val), mask=mask)
        else:
            for ow0 in range(0, OW, BLOCK):
                ow = ow0 + tl.arange(0, BLOCK)
                mask = ow < OW
                col = ow // 2
                a = tl.load(row_ptr + col, mask=mask, other=0.0)
                b = tl.load(row_ptr + col + 1, mask=mask, other=0.0)
                val = a + (b - a) * 0.5
                tl.store(out_ptr + (n * C + c) * OH * OW + oh * OW + ow,
                         tl.math.erf(val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        OH = int(H * self.scale_factor)
        OW = int(W * self.scale_factor)
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * C,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            BLOCK=256,
        )
        return out
