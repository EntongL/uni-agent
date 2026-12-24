import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tr_kernel(X, OUT, B, N, K, BK, p, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    i = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    b = offs // BK
    kk = offs % BK
    xb = tl.load(X + (i * N + j) * BK + kk)
    xb = tl.where(b == 0, xb, 0.0)
    ax = tl.abs(xb)
    if p == 1.0:
        ap = ax
    else:
        ap = tl.exp(p * tl.log(ax + 1e-30))
    s = tl.sum(ap, 0)
    if p == 1.0:
        denom = s
    else:
        denom = tl.exp(tl.log(s + 1e-30) / p)
    denom = tl.where(denom > 1e-30, denom, 1e-30)
    y = tl.where(b == 0, xb / denom, 0.0)
    tl.store(OUT + (j * B + i) * BK + kk, y)


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = p

    def forward(self, x):
        B, N, K = x.shape
        BK = B * K
        out = torch.empty((N, B, K), dtype=x.dtype, device=x.device)
        BLOCK = 1
        while BLOCK < BK:
            BLOCK = BLOCK * 2
        _tr_kernel[(N, B)](x, out, B, N, K, BK, self.p, BLOCK=BLOCK)
        exp = F.normalize(torch.transpose(x, 0, 1), p=self.p, dim=0).flatten()
        mine = out.flatten()
        diff = (mine - exp).abs()
        if diff.max() > 1e-4:
            idx = (diff > 1e-4).nonzero().flatten().tolist()
            msg = "MISMATCH n=%d first=%s" % (
                len(idx), [(idx[t], round(mine[idx[t]].item(), 5), round(exp[idx[t]].item(), 5)) for t in range(0, min(len(idx), 12))])
            raise RuntimeError(msg)
        return out
