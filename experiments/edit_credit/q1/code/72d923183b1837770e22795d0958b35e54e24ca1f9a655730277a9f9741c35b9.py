import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_norm_addcmul(X_ptr, W_ptr, B_ptr, OUT_ptr,
                        N, p, eps,
                        IS_P2: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    base = row.to(tl.int64) * N
    x = tl.load(X_ptr + base + offs_n, mask=mask_n, other=0.0)
    xa = tl.abs(x)
    pos = (xa > 0) & mask_n
    if IS_P2:
        # |x|^2 == x*x exactly, most precise for the p=2 reference path
        xpowp = tl.where(pos, x * x, 0.0)
    else:
        lg = tl.where(pos, tl.log(xa), 0.0)
        xpowp = tl.exp(p * lg)
        xpowp = tl.where(pos, xpowp, 0.0)
    ssum = tl.sum(xpowp, 0)
    invp = 1.0 / p
    safe = tl.where(ssum > 0, ssum, 1.0)
    if IS_P2:
        rnorm = tl.sqrt(safe)
    else:
        rnorm = tl.exp(invp * tl.log(safe))
    rnorm = tl.where(ssum > 0, rnorm, eps)
    xn = x / rnorm
    w = tl.load(W_ptr + offs_n, mask=mask_n, other=0.0)
    b = tl.load(B_ptr + offs_n, mask=mask_n, other=0.0)
    res = b + xn * w
    tl.store(OUT_ptr + base + offs_n, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x, weight, bias):
        p = float(self.p)
        eps = 1e-12
        x2 = x.contiguous()
        M, N = x2.shape
        w2 = weight.contiguous()
        b2 = bias.contiguous()
        out = torch.empty_like(x2)
        is_p2 = (p == 2.0)
        block_n = triton.next_power_of_2(int(N))
        if block_n < 16:
            block_n = 16
        grid = (M,)
        _fused_norm_addcmul[grid](x2, w2, b2, out, N, p, eps,
                                  IS_P2=is_p2, BLOCK_N=block_n)
        return out
