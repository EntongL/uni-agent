import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hs_kernel(
    X, HS,
    LAMBDA, L,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BN + tl.arange(0, BN)
    m = offs < L
    xv = tl.load(X + offs, mask=m, other=0.0)
    hs = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
    tl.store(HS + offs, hs, mask=m)


@triton.jit
def _pool_kernel(
    HS, OUT,
    K, S, L, O,
    BC: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    bc = pid % BC
    o0 = (pid // BC) * BO
    o = o0 + tl.arange(0, BO)
    ko = tl.arange(0, BK)
    omask = o < O
    offs = bc * L + o * S + ko[None, :]
    lm = (offs >= 0) & (offs < L) & omask[:, None]
    xv = tl.load(HS + offs, mask=lm, other=0.0)
    acc = tl.sum(xv, 1) / K
    ooffs = bc * O + o
    tl.store(OUT + ooffs, acc, mask=omask)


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
        BC = B * C
        hs = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        BN = 512
        _hs_kernel[(L // BN,)](x, hs, self.hardshrink_lambda, L, BN=BN)

        BK = 1
        while BK < K:
            BK *= 2
        BO = 8
        while BC * BO > 65535:
            BO //= 2
            if BO == 1:
                break
        _pool_kernel[(BC * ((O + BO - 1) // BO),)](
            hs, out, K, S, L, O, BC=BC, BO=BO, BK=BK)
        return out
