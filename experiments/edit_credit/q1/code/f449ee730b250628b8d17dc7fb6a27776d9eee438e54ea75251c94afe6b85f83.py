import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, OUT,
    LAMBDA, L, K, S, O,
    NTOT: tl.constexpr, BS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NTOT
    seg = pid % NTOT
    rbase = row * L
    s0 = seg * BS
    ko = tl.arange(0, BS)
    kk = tl.arange(0, BS)
    offs2 = (s0 + ko)[:, None] * S + kk[None, :]
    lm = (kk[None, :] < K) & (s0 + ko)[:, None] < O
    xv = tl.load(X + rbase + offs2, mask=lm, other=0.0)
    xv = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
    acc = tl.sum(xv, 1) / K
    tl.store(OUT + row * O + (s0 + ko), acc, mask=(s0 + ko) < O)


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
        out = torch.empty((B, C, O), device=x.device, dtype=x.dtype)

        BS = 512
        while BS < K:
            BS *= 2
        while BS < L:
            BS *= 2
        BS = min(BS, 1 << 16)
        NTOT = (L + BS - 1) // BS
        grid = BC * NTOT
        if grid > 65535:
            BS = BS * 2
            NTOT = (L + BS - 1) // BS
            grid = BC * NTOT
        _fused_kernel[(grid,)](
            x, out, self.hardshrink_lambda, L, K, S, O,
            NTOT=NTOT, BS=BS)
        return out
