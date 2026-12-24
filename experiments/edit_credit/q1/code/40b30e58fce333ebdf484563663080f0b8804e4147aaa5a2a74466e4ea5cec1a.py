import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest_kernel(
    X, OUT,
    S2: tl.constexpr,
    NHWC: tl.constexpr,
    NHWC_S2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NHWC

    # out flat layout: offs = n*(C*OH*OW) + ch*(OH*OW) + oh*OW + ow
    # nearest int-scale-2 source flat idx = offs // (scale*scale)
    x_idx = offs // S2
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

        NHWC = N * C * OH * OW
        S2 = scale * scale
        NHWC_S2 = N * C * H * W

        BLOCK = 256
        grid = (triton.cdiv(NHWC, BLOCK),)

        _upsample_neg_nearest_kernel[grid](
            x, out,
            S2=S2,
            NHWC=NHWC,
            NHWC_S2=NHWC_S2,
            BLOCK=BLOCK,
        )
        return out
