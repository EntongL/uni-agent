import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    C, L, OC,
    KS, ST, PD, DL,
    KMAX: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_o = tl.program_id(2)

    base = (pid_b * C + pid_c) * L
    lo = pid_o * ST - PD
    hi = lo + (KS - 1) * DL + 1

    m = tl.load(X + base + lo, mask=(lo >= 0) & (lo < L), other=float('-inf'))
    m = tl.sqrt(m)
    for k in tl.range(1, KMAX):
        pos = lo + k * DL
        valid = (pos >= 0) & (pos < L) & (k < KS)
        xv = tl.load(X + base + pos, mask=valid, other=float('-inf'))
        xv = tl.sqrt(xv)
        m = tl.maximum(m, xv)

    out_val = tl.maximum(m, float('-inf'))
    tl.store(OUT + (pid_b * C + pid_c) * OC + pid_o, out_val)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, dilation):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x):
        B, C, L = x.shape
        KS = self.kernel_size
        ST = self.stride
        PD = self.padding
        DL = self.dilation
        OC = (L + 2 * PD - DL * (KS - 1) - 1) // ST + 1
        out = torch.empty((B, C, OC), device=x.device, dtype=x.dtype)
        KMAX = triton.next_power_of_2(KS)
        grid = (B, C, OC)
        _sqrt_maxpool1d_kernel[grid](
            x, out, C, L, OC, KS, ST, PD, DL, KMAX=KMAX,
        )
        return out
