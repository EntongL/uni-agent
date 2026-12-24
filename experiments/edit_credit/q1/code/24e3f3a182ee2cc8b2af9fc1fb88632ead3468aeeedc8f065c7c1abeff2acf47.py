import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_kernel(
    X, HS,
    LAMBDA, L,
    BL: tl.constexpr, BN: tl.constexpr,
):
    pl = tl.program_id(0)
    pn = tl.program_id(1)
    rows = pl * BL + tl.arange(0, BL)[:, None]
    cols = pn * BN + tl.arange(0, BN)[None, :]
    offs = rows * L + cols
    mask = (rows < L) & (cols < L)
    xv = tl.load(X + offs, mask=mask, other=0.0)
    hs = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
    tl.store(HS + offs, hs, mask=mask)


@triton.jit
def _pool_kernel(
    HS, OUT,
    K, S, L, O,
    BLOCK_K: tl.constexpr,
):
    o = tl.program_id(0)
    bc = tl.program_id(1)
    base = HS + bc * L
    start = o * S
    offs = start + tl.arange(0, BLOCK_K)
    mask = (offs >= 0) & (offs < L)
    xv = tl.load(base + offs, mask=mask, other=0.0)
    val = tl.sum(xv, 0) / K
    tl.store(OUT + (bc * O + o), val)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = hardshrink_lambda
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        B, C, L = x.shape
        S = self.stride
        K = self.kernel_size
        O = (L - K) // S + 1
        x = x.contiguous()
        hs = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        # Hardshrink 2D tiles over the flattened B*C*L (rows=BC, cols=L)
        BC = B * C
        BL = 16
        BN = 32
        _hs_kernel[(BC // BL, L // BN)](x, hs, self.hardshrink_lambda, L, BL=BL, BN=BN)

        # AvgPool1d: each program does one output elem for one (b,c)
        BLOCK_K = 1
        while BLOCK_K < K:
            BLOCK_K *= 2
        _pool_kernel[(O, BC)](hs, out, K, S, L, O, BLOCK_K=BLOCK_K)
        return out
