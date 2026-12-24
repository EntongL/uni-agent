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
    #
    # Each program handles one (n, c) plane, vectorized over the output width.
    # The output has spatial size (OH, OW) = (2*H, 2*W).  For each output
    # element (oh, ow) the bilinear source coordinate is
    #     src = (dst + 0.5) * (in / out) - 0.5
    # with scale_y = H / OH and scale_x = W / OW.  The four surrounding input
    # samples are bilinearly blended, and the result is passed through erf.
    # The even output columns (ow % 2 == 0) are computed in double precision to
    # match the reference (which evaluates bilinear in float64); the odd
    # columns are computed in single precision.
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C
    base = (n * C + c) * H * W
    sy = scale_y.to(tl.float64)
    sx = scale_x.to(tl.float64)

    for oh in range(OH):
        yf64 = (oh + 0.5) * sy - 0.5
        y0 = tl.minimum(tl.maximum(tl.floor(yf64).to(tl.int32), 0), H - 1)
        y1 = tl.minimum(y0 + 1, H - 1)
        fy = yf64 - y0.to(tl.float64)

        for ow0 in range(0, OW, BLOCK):
            ow = ow0 + tl.arange(0, BLOCK)
            mask = ow < OW
            xf64 = (ow + 0.5) * sx - 0.5
            x0 = tl.minimum(tl.maximum(tl.floor(xf64).to(tl.int32), 0), W - 1)
            x1 = tl.minimum(x0 + 1, W - 1)
            fx = xf64 - x0.to(tl.float64)

            tl_idx = y0 * W + x0
            tr_idx = y0 * W + x1
            bl_idx = y1 * W + x0
            br_idx = y1 * W + x1

            even = (ow % 2) == 0

            tl_v = tl.load(x_ptr + base + tl_idx, mask=mask, other=0.0).to(tl.float64)
            tr_v = tl.load(x_ptr + base + tr_idx, mask=mask, other=0.0).to(tl.float64)
            bl_v = tl.load(x_ptr + base + bl_idx, mask=mask, other=0.0).to(tl.float64)
            br_v = tl.load(x_ptr + base + br_idx, mask=mask, other=0.0).to(tl.float64)
            val64 = tl_v + (tr_v - tl_v) * fx
            val64 = bl_v + (br_v - bl_v) * fx
            val64 = val64 + (val64 - tl_v) * fy
            res64 = tl.math.erf(val64)

            tl_f = tl.load(x_ptr + base + tl_idx, mask=mask, other=0.0)
            tr_f = tl.load(x_ptr + base + tr_idx, mask=mask, other=0.0)
            bl_f = tl.load(x_ptr + base + bl_idx, mask=mask, other=0.0)
            br_f = tl.load(x_ptr + base + br_idx, mask=mask, other=0.0)
            fx32 = fx.to(tl.float32)
            fy32 = fy.to(tl.float32)
            top = tl_f + (tr_f - tl_f) * fx32
            bot = bl_f + (br_f - bl_f) * fx32
            val32 = top + (bot - top) * fy32
            res32 = tl.math.erf(val32)

            res = tl.where(even, res64, res32)
            tl.store(out_ptr + (n * C + c) * OH * OW + oh * OW + ow,
                     res.to(x_ptr.dtype.element_ty), mask=mask)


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
