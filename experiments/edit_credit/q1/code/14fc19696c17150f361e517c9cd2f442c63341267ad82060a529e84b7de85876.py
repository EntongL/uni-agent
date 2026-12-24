import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr, C, H, W, OH, OW,
                          sf, n_elem, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem

    # out (N,C,OH,OW) is contiguous; recover spatial coords
    ohw = offs % (OH * OW)
    ow = ohw % OW
    oh = (ohw // OW).to(tl.int32)
    plane = (offs // (OH * OW)).to(tl.int32)  # = b*C + c
    b32 = (plane // C).to(tl.int32)
    c32 = (plane - b32 * C).to(tl.int32)

    # bilinear (align_corners=False): src = sf*(o-0.5)
    ohf = oh.to(tl.float32) - 0.5
    owf = ow.to(tl.float32) - 0.5
    src_h = sf * ohf
    src_w = sf * owf
    hi = tl.floor(src_h).to(tl.int32)
    wi = tl.floor(src_w).to(tl.int32)
    fh = src_h - hi.to(tl.float32)
    fw = src_w - wi.to(tl.float32)
    hi1 = tl.minimum(hi + 1, H - 1)
    wi1 = tl.minimum(wi + 1, W - 1)

    plane_base = (b32 * C + c32).to(tl.int64) * (H * W)
    off00 = plane_base + (hi.to(tl.int64) * W + wi.to(tl.int64))
    off01 = plane_base + (hi.to(tl.int64) * W + wi1.to(tl.int64))
    off10 = plane_base + (hi1.to(tl.int64) * W + wi.to(tl.int64))
    off11 = plane_base + (hi1.to(tl.int64) * W + wi1.to(tl.int64))

    v00 = tl.load(x_ptr + off00, mask=mask, other=0.0).to(tl.float32)
    v01 = tl.load(x_ptr + off01, mask=mask, other=0.0).to(tl.float32)
    v10 = tl.load(x_ptr + off10, mask=mask, other=0.0).to(tl.float32)
    v11 = tl.load(x_ptr + off11, mask=mask, other=0.0).to(tl.float32)

    top = v00 + (v01 - v00) * fw
    bot = v10 + (v11 - v10) * fw
    val = top + (bot - top) * fh

    v2 = val * val
    v3 = v2 * val
    erf = 0.14763241069024527 * (val + 0.044715 * v3)
    gelu = 0.5 * val * (1.0 + erf)

    tl.store(out_ptr + offs, gelu.to(out_ptr.dtype.element_ty), mask=mask)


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

        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        n_elem = N * C * OH * OW
        BLOCK_SIZE = 128
        grid = ((n_elem + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out
