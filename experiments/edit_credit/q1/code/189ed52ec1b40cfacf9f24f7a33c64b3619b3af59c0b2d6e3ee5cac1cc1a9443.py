import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_lnrowsum_kernel(
    Xp, Wp, Bp, Op,
    B, F, FBLK, EPS,
):
    pid = tl.program_id(0)
    rbase = pid.to(tl.int64) * F
    offs = tl.arange(0, FBLK)
    msk = offs < F
    xp = Xp + rbase + offs.to(tl.int64)
    wgp = Wp + offs
    bgp = Bp + offs

    xb = tl.load(xp, mask=msk, other=0.0).to(tl.float32)
    wv = tl.load(wgp, mask=msk, other=0.0).to(tl.float32)
    bv = tl.load(bgp, mask=msk, other=0.0).to(tl.float32)

    invF = 1.0 / F
    mu = tl.sum(xb) * invF
    xc = xb - mu
    v = tl.sum(xc * xc) * invF
    inv_std = 1.0 / tl.sqrt(v + EPS)
    xs = xc * inv_std

    wdotxs = tl.sum(wv * xs)
    bsum = tl.sum(bv)
    wsum = tl.sum(wv)
    bsum_xmu = tl.sum(bv * mu)

    rowval = (wdotxs + (bsum + wsum * mu) * inv_std + bsum_xmu)
    tl.store(Op + pid, rowval.to(Op.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, num_classes):
        super(ModelNew, self).__init__()
        self.num_features = int(num_features)
        self.num_classes = int(num_classes)
        self.ln = nn.LayerNorm(self.num_features)

    def forward(self, x):
        F = self.num_features
        B = x.shape[0]
        xw = x.reshape(B, -1)
        xf = xw.contiguous().float()
        wf = self.ln.weight.detach().float().contiguous()
        bf = self.ln.bias.detach().float().contiguous()
        eps = float(self.ln.eps)
        out = torch.empty(B, dtype=xf.dtype, device=x.device)
        FBLK = triton.next_power_of_2(F)
        _fused_lnrowsum_kernel[(B,)](xf, wf, bf, out, B, F, FBLK, eps, num_warps=1)
        return out


def get_init_inputs():
    return [128, 10]


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


__all__ = ['ModelNew', 'get_init_inputs', 'get_inputs']
