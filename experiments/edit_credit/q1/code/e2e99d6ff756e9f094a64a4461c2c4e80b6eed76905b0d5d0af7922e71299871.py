import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tr_kernel(X, OUT, B, N, K, BK, p, BLOCK: tl.constexpr):
    # program (j,i): load X[i,j,:] (K), Lp-norm over K, store OUT[j,i,:] = x / norm
    j = tl.program_id(0)
    i = tl.program_id(1)
    kk = tl.arange(0, BLOCK)
    x = tl.load(X + (i * N + j) * BK + kk)
    ax = tl.abs(x)
    ap = tl.exp(p * tl.log(ax + 1e-30))
    s = tl.sum(ap, 0)
    denom = tl.exp(tl.log(s + 1e-30) / p)
    denom = tl.where(denom > 1e-30, denom, 1e-30)
    y = x / denom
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
        return out
