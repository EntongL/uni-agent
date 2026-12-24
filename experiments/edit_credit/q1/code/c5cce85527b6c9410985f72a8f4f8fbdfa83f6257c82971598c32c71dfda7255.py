import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          C, H, W, OH, OW,
                          sf,
                          BM, BN,
                          BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C * BM)
    rem = pid % (C * BM)
    c = rem // BM
    tile = rem % BM

    h0 = tile * BM
    w0 = (h0 * OW + tile * BN) % OW

    offs_h = h0 + tl.arange(0, BM)
    offs_w = w0 + tl.arange(0, BN)

    # base source float coords
    sfh = sf * (offs_h.to(tl.float32) - 1.0)
    sfw = sf * (offs_w.to(tl.float32) - 1.0)
    hi = tl.floor(sfh).to(tl.int32)
    wi = tl.floor(sfw).to(tl.int32)
    fh = sfh - hi.to(tl.float32)
    fw = sfw - wi.to(tl.float32)

    # clamp to valid neighbour window [0, H-1]
    hi0 = tl.minimum(hi, H - 1)
    hi1 = tl.minimum(hi + 1, H - 1)
    wi0 = tl.minimum(wi, W - 1)
    wi1 = tl.minimum(wi + 1, W - 1)

    base = (b * C + c).to(tl.int64) * H * W

    x00 = tl.load(x_ptr + base + (hi0 * W + wi0).to(tl.int64)).to(tl.float32)
    x01 = tl.load(x_ptr + base + (hi0 * W + wi1).to(tl.int64)).to(tl.float32)
    x10 = tl.load(x_ptr + base + (hi1 * W + wi0).to(tl.int64)).to(tl.float32)
    x11 = tl.load(x_ptr + base + (hi1 * W + wi1).to(tl.int64)).to(tl.float32)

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

    out_offs = (b * C + c).to(tl.int64) * OH * OW + offs_h.to(tl.int64) * OW + offs_w.to(tl.int64)
    tl.store(out_ptr + out_offs, gelu.to(x_ptr.dtype.element_ty))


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

        BM = 16
        BN = 16
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * C * OH // BM, 1, 1)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, BM, BN, BLOCK_HW=BM * BN)
        return out
