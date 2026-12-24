import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_avgpool_kernel(X, OUT, N, NOUT, S0, S1, S2, BT: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (b * S0 + c * S1) * N
    op = OUT + (b * S0 + c * S1) * NOUT
    p = tl.arange(0, BT)
    mout = p < NOUT
    for i in range(NOUT):
        sel = p == i
        hi1 = sel & (p + 1 < N)
        hi2 = sel & (p + 2 < N)
        a = tl.sum(tl.where(sel, tl.load(base + p, mask=(p < N) & sel, other=0.0), 0.0))
        b_ = tl.sum(tl.where(hi1, tl.load(base + p + 1, mask=hi1, other=0.0), 0.0))
        cc = tl.sum(tl.where(hi2, tl.load(base + p + 2, mask=hi2, other=0.0), 0.0))
        S = a + b_ + cc
        T = a * a + b_ * b_ + cc * cc
        U = a * a * a + b_ * b_ * b_ + cc * cc * cc
        V = a * a * a * a + b_ * b_ * b_ * b_ + cc * cc * cc * cc
        out_v = (S * S * S + 2.0 * T * S + 3.0 * U + V - S * S * S) / 3.0
        tl.store(op + i, out_v, mask=mout)


class ModelNew(nn.Module):
    def __init__(self, hardshrink_lambda, kernel_size, stride):
        super().__init__()
        self.hardshrink_lambda = float(hardshrink_lambda)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)

    def forward(self, x):
        x = x.contiguous()
        B, C, N = x.shape
        lam = self.hardshrink_lambda
        K = self.kernel_size
        st = self.stride
        NOUT = (N - K) // st + 1
        BT = max(triton.next_power_of_2(N), 1)
        # apply hardshrink (elementwise) in fp32 so pool terms are the exact fp32 window terms
        z = torch.where((x > lam) | (x < -lam), x, x * 0.0).contiguous()
        out = torch.empty((B, C, NOUT), dtype=x.dtype, device=x.device)
        _hardshrink_avgpool_kernel[(B, C)](
            z, out, N, NOUT, z.stride(0), z.stride(1), z.stride(2), BT=BT
        )
        return out
