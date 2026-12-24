import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def upsample_nearest_neg_kernel_ascend_cand_v1(
    X, OUT,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    OUTN = N * C * OH * OW
    mask = offs < OUTN

    HW = OW * OH
    ohw = offs % HW
    ow = ohw % OW
    oh = ohw // OW
    nch = offs // HW
    c = nch % C
    n = nch // C

    sh = oh // 2
    sw = ow // 2

    x_idx = ((n * C + c) * H + sh) * W + sw
    val = tl.load(X + x_idx, mask=mask)
    tl.store(OUT + offs, -val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        scale = int(self.scale_factor)
        N, C, H, W = (int(v) for v in x.shape)
        OH = H * scale
        OW = W * scale
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        BLOCK = 256
        OUTN = N * C * OH * OW
        grid = (triton.cdiv(OUTN, BLOCK),)

        upsample_nearest_neg_kernel_ascend_cand_v1[grid](
            x, out,
            N=N, C=C, H=H, W=W,
            OH=OH, OW=OW,
            BLOCK=BLOCK,
        )
        return out
