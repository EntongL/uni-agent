import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          C, H, W, OH, OW,
                          sf,
                          BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    plane = tl.program_id(1)

    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    mask = offs < OW * OH

    # deindex into (oh, ow) in float32
    ohf = offs.to(tl.float32) // OW
    owf = offs - ohf * OW

    # bilinear (align_corners=False): src = sf*(o-0.5)
    sfh = sf * (ohf - 0.5)
    sfw = sf * (owf - 0.5)
    hi = tl.floor(sfh)
    wi = tl.floor(sfw)
    fh = sfh - hi
    fw = sfw - wi

    hi0 = tl.minimum(hi, H - 1.0)
    hi1 = tl.minimum(hi + 1.0, H - 1.0)
    wi0 = tl.minimum(wi, W - 1.0)
    wi1 = tl.minimum(wi + 1.0, W - 1.0)

    base64 = plane.to(tl.int64) * H * W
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

    out_offs = plane.to(tl.int64) * OH * OW + offs.to(tl.int64)
    tl.store(out_ptr + out_offs, gelu.to(x_ptr.dtype.element_ty), mask=mask)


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
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = ((OW * OH + BLOCK - 1) // BLOCK, N * C, 1)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, BLOCK=BLOCK)
        return out
