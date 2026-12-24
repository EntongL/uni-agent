import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bilinear_gelu_kernel(x_ptr, out_ptr,
                          C, H, W, OH, OW,
                          sf,
                          BM: tl.constexpr):
    pid = tl.program_id(0)
    n_per_plane = OH // BM
    b = pid // (C * n_per_plane)
    rem = pid - b * (C * n_per_plane)
    c = rem // n_per_plane
    blk = rem - c * n_per_plane

    oh = blk * BM + tl.arange(0, BM)
    ow = tl.arange(0, OW)
    oh2 = oh[:, None]
    ow2 = ow[None, :]

    # bilinear (align_corners=False): src = sf*(o-0.5)
    hi = tl.floor(sf * (oh2.to(tl.float32) - 0.5))
    wi = tl.floor(sf * (ow2.to(tl.float32) - 0.5))
    fh = sf * (oh2.to(tl.float32) - 0.5) - hi
    fw = sf * (ow2.to(tl.float32) - 0.5) - wi

    # contiguous 2D block gather around (hi, wi)
    lo = tl.minimum(hi, H - 1.0)
    l0 = tl.maximum(lo - 1.0, 0.0)
    l1 = tl.maximum(lo, 0.0)
    l2 = tl.minimum(lo + 1.0, H - 1.0)
    w0 = tl.maximum(wi - 1.0, 0.0)
    w1 = tl.maximum(wi, 0.0)
    w2 = tl.minimum(wi + 1.0, W - 1.0)

    c64 = (b * C + c).to(tl.int64) * H * W
    a00 = tl.load(x_ptr + c64 + (l0 * W + w0).to(tl.int64)).to(tl.float32)
    a01 = tl.load(x_ptr + c64 + (l0 * W + w1).to(tl.int64)).to(tl.float32)
    a02 = tl.load(x_ptr + c64 + (l0 * W + w2).to(tl.int64)).to(tl.float32)
    a10 = tl.load(x_ptr + c64 + (l1 * W + w0).to(tl.int64)).to(tl.float32)
    a11 = tl.load(x_ptr + c64 + (l1 * W + w1).to(tl.int64)).to(tl.float32)
    a12 = tl.load(x_ptr + c64 + (l1 * W + w2).to(tl.int64)).to(tl.float32)
    a20 = tl.load(x_ptr + c64 + (l2 * W + w0).to(tl.int64)).to(tl.float32)
    a21 = tl.load(x_ptr + c64 + (l2 * W + w1).to(tl.int64)).to(tl.float32)
    a22 = tl.load(x_ptr + c64 + (l2 * W + w2).to(tl.int64)).to(tl.float32)

    a = tl.floor(fh)
    b_ = tl.floor(fw)
    a1m = 1.0 - a
    b1m = 1.0 - b_
    wa00 = a1m * b1m
    wa01 = a1m * b_
    wa10 = a * b1m
    wa11 = a * b_

    v = (wa00 * a00 + wa01 * a01 + wa10 * a10 + wa11 * a11
         + wa00 * a10 + wa01 * a11 + wa10 * a20 + wa11 * a21
         + wa00 * a01 + wa01 * a02 + wa10 * a11 + wa11 * a12
         + wa00 * a11 + wa01 * a12 + wa10 * a21 + wa11 * a22)

    v2 = v * v
    v3 = v2 * v
    erf = 0.14763241069024527 * (v + 0.044715 * v3)
    gelu = 0.5 * v * (1.0 + erf)

    out_offs = (b * C + c).to(tl.int64) * OH * OW + oh2.to(tl.int64) * OW + ow2.to(tl.int64)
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

        BM = 8
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)
        grid = (N * C * (OH // BM), 1, 1)
        _bilinear_gelu_kernel[grid](
            x, out, C, H, W, OH, OW, sf, BM=BM)
        return out
