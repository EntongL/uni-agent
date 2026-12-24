import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(
    X, OUT,
    LAMBDA, L, K, S, O, BC,
    BO: tl.constexpr,
):
    bc = tl.program_id(0)
    obase = tl.program_id(1) * BO
    rbase = bc * L
    rbaseO = bc * O
    ovec = obase + tl.arange(0, BO)
    for o in tl.range(obase, O, BO):
        off = rbase + o * S + tl.arange(0, K)
        m = off < rbase + L
        xv = tl.load(X + off, mask=m, other=0.0)
        xv = tl.where(tl.abs(xv) > LAMBDA, xv, 0.0)
        val = tl.sum(xv) / K
        tl.store(OUT + rbaseO + o, val)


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

        BO = 16
        while BC * ((O + BO - 1) // BO) > 65535:
            BO //= 2
            if BO == 1:
                break
        otiles = (O + BO - 1) // BO
        _fused_kernel[(BC, otiles)](
            x, out, self.hardshrink_lambda, L, K, S, O, BC, BO=BO)
        return out
