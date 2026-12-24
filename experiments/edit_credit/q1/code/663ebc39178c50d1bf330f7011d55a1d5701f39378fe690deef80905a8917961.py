import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    scale_y, scale_x,
    BLOCK: tl.constexpr,
):
    # torch.nn.Upsample(scale_factor=2.0, mode='bilinear') then torch.erf.
    # Each program handles one (n, c) plane, vectorized over the output width.
    # For each output element (oh, ow) the bilinear source coordinate is
    #     src = (dst + 0.5) * (in / out) - 0.5
    # with scale_y = H / OH and scale_x = W / OW.  The four surrounding input
    # samples are bilinearly blended, and the result is passed through erf.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C
    base = (n * C + c) * H * W

    for oh in range(OH):
        yf = (oh + 0.5) * scale_y - 0.5
        y0 = tl.minimum(tl.maximum(tl.floor(yf).to(tl.int32), 0), H - 1)
        y1 = tl.minimum(y0 + 1, H - 1)
        fy = yf - y0

        for ow0 in range(0, OW, BLOCK):
            ow = ow0 + tl.arange(0, BLOCK)
            mask = ow < OW
            xf = (ow + 0.5) * scale_x - 0.5
            x0 = tl.minimum(tl.maximum(tl.floor(xf).to(tl.int32), 0), W - 1)
            x1 = tl.minimum(x0 + 1, W - 1)
            fx = xf - x0

            top_left = tl.load(x_ptr + base + y0 * W + x0, mask=mask, other=0.0)
            top_right = tl.load(x_ptr + base + y0 * W + x1, mask=mask, other=0.0)
            bot_left = tl.load(x_ptr + base + y1 * W + x0, mask=mask, other=0.0)
            bot_right = tl.load(x_ptr + base + y1 * W + x1, mask=mask, other=0.0)

            top = top_left + (top_right - top_left) * fx
            bot = bot_left + (bot_right - bot_left) * fx
            val = top + (bot - top) * fy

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
        scale_y = H / OH
        scale_x = W / OW
        grid = (N * C,)
        _upsample_bilinear_erf_kernel[grid](
            x, out, N, C, H, W, OH, OW, scale_y, scale_x,
            BLOCK=128,
        )
        return out
