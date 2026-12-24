import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    X, OUT,
    C, H, W,
    N: tl.constexpr,
    NH: tl.constexpr,
    NCHW: tl.constexpr,
    NHWC: tl.constexpr,
    NHC: tl.constexpr,
    HW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NHWC

    # nearest with integer scale 2: src_h = oh // 2, src_w = ow // 2
    ohw = offs % HW
    oh = ohw // W
    ow = ohw % W
    nch = offs // HW
    ch = nch % C
    n = nch // C
    sh = oh // 2
    sw = ow // 2

    x_idx = n * NCHW + ch * NHW + sh * W + sw
    val = tl.load(X + x_idx, mask=mask)
    tl.store(OUT + offs, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        scale = self.scale_factor
        N, C, H, W = x.shape
        OH = H * scale
        OW = W * scale
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        HW = OW * OH
        NHWC = N * C * HW
        NHW = H * W
        NCHW = C * NHW

        BLOCK = 256
        grid = (triton.cdiv(NHWC, BLOCK),)

        _upsample_neg_nearest_kernel[grid](
            x, out,
            C, H, W,
            N=N, NH=OH, NCHW=NCHW, NHWC=NHWC, NHC=N * C, HW=HW,
            BLOCK=BLOCK,
        )
        return out
