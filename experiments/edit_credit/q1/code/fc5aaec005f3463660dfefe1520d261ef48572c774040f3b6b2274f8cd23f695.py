import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sqrt_maxpool1d_kernel(
    X, OUT,
    B, C, L, OC,
    KS, ST, PD, DL,
    BC: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_o = tl.program_id(1)

    lo = pid_o * ST - PD

    cvec = tl.arange(0, BC)
    base = (pid_b * C + cvec) * L
    valid_c = cvec < C

    m = tl.load(X + base + lo, mask=valid_c & ((lo >= 0) & (lo < L)), other=float('-inf'))
    m = tl.sqrt(m)
    for k in tl.range(1, KS):
        pos = lo + k * DL
        valid = valid_c & (pos >= 0) & (pos < L)
        xv = tl.load(X + base + pos, mask=valid, other=float('-inf'))
        xv = tl.sqrt(xv)
        m = tl.maximum(m, xv)

    m = tl.maximum(m, float('-inf'))
    tl.store(OUT + (pid_b * C + cvec) * OC + pid_o, m, mask=valid_c)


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
        BC = triton.next_power_of_2(C)
        grid = (B, OC)
        _sqrt_maxpool1d_kernel[grid](
            x, out, B, C, L, OC, KS, ST, PD, DL, BC=BC,
        )
        return out
