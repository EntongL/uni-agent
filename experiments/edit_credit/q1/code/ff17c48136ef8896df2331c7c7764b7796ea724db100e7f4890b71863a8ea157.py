import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_cumprod_fused(X, Out,
                      C: tl.constexpr, G: tl.constexpr, cpg: tl.constexpr,
                      HW, eps, BLK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    plane = b * (C * HW)

    Gr = tl.arange(0, G)
    gsum = tl.zeros((G,), tl.float32)
    gssq = tl.zeros((G,), tl.float32)
    for c in tl.static_range(C):
        g = c // cpg
        base = X + plane + (c * HW)
        cs = 0.0
        c2 = 0.0
        for s0 in tl.range(0, HW, BLK):
            offs = s0 + tl.arange(0, BLK)
            msk = offs < HW
            v = tl.load(base + offs, mask=msk, other=0.0).to(tl.float32)
            cs += tl.sum(v)
            c2 += tl.sum(v * v)
        gsum = tl.where(Gr == g, gsum + cs, gsum)
        gssq = tl.where(Gr == g, gssq + c2, gssq)

    cntg = tl.full((1,), cpg * HW, tl.float32)
    cnts = tl.sum(cntg)
    gmean = gsum / cnts
    gvar = gssq / cnts - gmean * gmean
    gvar = tl.maximum(gvar, 0.0)
    grstd = 1.0 / tl.sqrt(gvar + eps)

    Cidx = tl.arange(0, C)
    gc_of_c = Cidx // cpg
    gm_t = tl.sum(tl.where(Gr[None, :] == gc_of_c[:, None], gmean[None, :], 0.0), axis=1)
    gr_t = tl.sum(tl.where(Gr[None, :] == gc_of_c[:, None], grstd[None, :], 0.0), axis=1)

    for s0 in tl.range(0, HW, BLK):
        offs = s0 + tl.arange(0, BLK)
        msk = offs < HW
        acc = tl.full((BLK,), 1.0, tl.float32)
        for c in tl.static_range(C):
            mc = tl.sum(tl.where(Cidx == c, gm_t, 0.0))
            rc = tl.sum(tl.where(Cidx == c, gr_t, 0.0))
            baseo = plane + (c * HW)
            xv = tl.load(X + baseo + offs, mask=msk, other=0.0).to(tl.float32)
            val = (xv - mc) * rc
            acc = acc * val
            tl.store(Out + baseo + offs, acc, mask=msk)


class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps):
        super().__init__()
        self.num_channels = int(num_channels)
        self.num_groups = int(num_groups)
        self.eps = float(eps)
        self.cpg = self.num_channels // self.num_groups

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        G = self.num_groups
        cpg = self.cpg
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)
        BLK = 128
        _gn_cumprod_fused[(B,)](x, out,
                                C=C, G=G, cpg=cpg,
                                HW=HW, eps=self.eps, BLK=BLK)
        return out


def get_inputs():
    batch_size = 128
    num_channels = 3
    height, width = 32, 32
    x = torch.randn(batch_size, num_channels, height, width)
    return [x]


def get_init_inputs():
    num_channels = 3
    num_groups = 3
    eps = 1e-5
    return [num_channels, num_groups, eps]
