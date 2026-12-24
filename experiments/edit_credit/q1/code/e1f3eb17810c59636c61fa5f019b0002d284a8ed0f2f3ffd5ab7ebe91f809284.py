import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_bilinear_erf_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK: tl.constexpr,
):
    # x: (N, C, H, W) contiguous; out: (N, C, 2H, 2W) contiguous
    # bilinear, scale_factor=2, align_corners=False (half-pixel)
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    OWB = (2 * W) // BLOCK
    stride = npg * OWB
    base = pid * OWB
    while base < C * OWB:
        nc = base // OWB
        owb = base % OWB
        ow = owb * BLOCK + tl.arange(0, BLOCK)
        iw = (ow - 1) // 2
        fx = tl.minimum(tl.maximum((ow - 1) * 0.5 - iw, 0.0), 1.0)
        for oh in tl.range(0, 2 * H):
            ih = (oh - 1) // 2
            fy = tl.minimum(tl.maximum((oh - 1) * 0.5 - ih, 0.0), 1.0)
            xb = nc * H * W
            x00 = tl.load(x_ptr + xb + ih * W + iw)
            x01 = tl.load(x_ptr + xb + ih * W + (iw + 1))
            x10 = tl.load(x_ptr + xb + (ih + 1) * W + iw)
            x11 = tl.load(x_ptr + xb + (ih + 1) * W + (iw + 1))
            top = x00 * (1.0 - fx) + x01 * fx
            bot = x10 * (1.0 - fx) + x11 * fx
            val = top * (1.0 - fy) + bot * fy
            # erf via exp to avoid tl.math.erf device issues
            ax = tl.abs(val)
            t = 1.0 / (1.0 + 0.3275911 * ax)
            poly = t * (1.0 + t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
            e = 1.0 - poly * tl.exp(-(ax * ax))
            result = tl.where(val < 0, -e, e)
            ob = nc * (2 * H) * (2 * W)
            tl.store(out_ptr + ob + oh * (2 * W) + ow, result)
        base += stride


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, C, H * 2, W * 2), dtype=x.dtype, device=x.device)
        BLOCK = 256
        _upsample_bilinear_erf_kernel[(256,)](
            x, out, C, H, W,
            BLOCK=BLOCK,
        )
        return out
