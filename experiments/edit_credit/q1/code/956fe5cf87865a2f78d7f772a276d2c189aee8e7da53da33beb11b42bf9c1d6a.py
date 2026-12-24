import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_square_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    PW, PH,
    value,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # output dims: (B, C, H+2*PH, W+2*PW)
    OH = H + 2 * PH
    OW = W + 2 * PW
    CWH = C * OH * OW

    b = offs // CWH
    r = offs % CWH
    c = r // (OH * OW)
    r2 = r % (OH * OW)
    oh = r2 // OW
    ow = r2 % OW

    ih = oh - PH
    iw = ow - PW

    inside = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

    xflat = ((b * C + c) * H + ih) * W + iw
    # Clamp the source index into the valid range so the masked load is safe;
    # out-of-range lanes are replaced by the pad `value` below.
    s_oh = tl.where(inside, ih, 0)
    s_ow = tl.where(inside, iw, 0)
    xflat_c = ((b * C + c) * H + s_oh) * W + s_ow
    xval = tl.load(x_ptr + xflat_c, mask=mask & inside, other=0.0)
    xval = tl.where(inside, xval, value)

    # torch.addcmul(padded, 0, padded) == padded * padded
    out = xval * xval
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        PW = self.pad_width
        PH = self.pad_height
        OH = H + 2 * PH
        OW = W + 2 * PW
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        total = B * C * OH * OW
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_square_kernel[grid](
            x, out,
            B, C, H, W,
            PW, PH,
            self.value,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
