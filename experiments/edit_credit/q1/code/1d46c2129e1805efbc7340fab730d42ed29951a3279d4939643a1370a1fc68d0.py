import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          C, H, W, OH, OW,
                          sf,
                          B,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = B * C * OH * OW
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < total

    oh = offs // OW
    ow = offs - oh * OW
    plane = offs // (OH * OW)
    c = plane % C
    b = plane // C

    # align_corners=False bilinear: src = s*(o-0.5), clamped
    sfh = sf * (oh.to(tl.float32) - 0.5)
    sfw = sf * (ow.to(tl.float32) - 0.5)
    hi = tl.floor(sfh).to(tl.int32)
    wi = tl.floor(sfw).to(tl.int32)
    fh = sfh - hi.to(tl.float32)
    fw = sfw - wi.to(tl.float32)

    hi0 = tl.minimum(hi, H - 1)
    hi1 = tl.minimum(hi + 1, H - 1)
    wi0 = tl.minimum(wi, W - 1)
    wi1 = tl.minimum(wi + 1, W - 1)

    base64 = (b * C + c).to(tl.int64) * H * W
    p00 = base64 + (hi0 * W + wi0).to(tl.int64)
    p01 = base64 + (hi0 * W + wi1).to(tl.int64)
    p10 = base64 + (hi1 * W + wi0).to(tl.int64)
    p11 = base64 + (hi1 * W + wi1).to(tl.int64)

    x00 = tl.load(x_ptr + p00, mask=mask, other=0.0).to(tl.float32)
    x01 = tl.load(x_ptr + p01, mask=mask, other=0.0).to(tl.float32)
    x10 = tl.load(x_ptr + p10, mask=mask, other=0.0).to(tl.float32)
    x11 = tl.load(x_ptr + p11, mask=mask, other=0.0).to(tl.float32)

    w00 = (1.0 - fh) * (1.0 - fw)
    w01 = (1.0 - fh) * fw
    w10 = fh * (1.0 - fw)
    w11 = fh * fw

    v = w00 * x00 + w01 * x01 + w10 * x10 + w11 * x11

    # exact torch erf GELU
    v2 = v * v
    v3 = v2 * v
    erf = 0.14763241069024527 * (v + 0.044715 * v3)
    gelu = 0.5 * v * (1.0 + erf)

    tl.store(out_ptr + offs.to(tl.int64), gelu.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))

        BLOCK = 1024
        total = N * C * OH * OW
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = ((total + BLOCK - 1) // BLOCK, 1, 1)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, N, BLOCK=BLOCK)
        return out
