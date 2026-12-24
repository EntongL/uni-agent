import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr,          # input  (N*C*L) contiguous fp32
    o_ptr,          # output (N*C*Lp) contiguous fp32, Lp = L // KS
    N, C, L, Lp,    # scalars (ints)
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    total = C * Lp  # N == 1 handled by folding N into C stride below; here N*C*Lp

    # We launch over the full output numel = N*C*Lp. Map flat out idx -> (n, c, po).
    # Layout out[n, c, po]: idx = (n*C + c)*Lp + po
    # We handle N==1 fast path but write general via div/mod.
    n = offs // (C * Lp)
    rem = offs % (C * Lp)
    c = rem // Lp
    po = rem % Lp

    # Input flat index for (n, c, po*KS + j), KS=2, stride=2
    # in[n, c, in_l]: in_l = po*2 + j ; idx_in = (n*C + c)*L + in_l
    base_in = (n * C + c) * L
    i0 = offs + 0  # not used
    lin0 = po * 2 + 0
    lin1 = po * 2 + 1

    mask = offs < (N * C * Lp)
    in_off0 = base_in + lin0
    in_off1 = base_in + lin1

    v0 = tl.load(x_ptr + in_off0, mask=mask, other=0.0)
    v1 = tl.load(x_ptr + in_off1, mask=mask, other=0.0)

    avg = (v0 + v1) * 0.5

    # exact GELU: x * 0.5 * (1 + erf(x / sqrt(2)))
    SINV2 = 0.7071067811865476  # 1/sqrt(2)
    # erf via exp-based tanh-free exact erf is not elementary; use libdevice erf
    erf_x = tl.math.erf(avg * SINV2)
    y = avg * 0.5 * (1.0 + erf_x)

    tl.store(o_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, L = x.shape
        KS = 2
        S = 2
        Lp = (L - KS) // S + 1  # = L // 2 for divisible case
        out = torch.empty((N, C, Lp), device=x.device, dtype=x.dtype)

        total = N * C * Lp
        BLK = 128
        grid = (triton.cdiv(total, BLK),)
        _avgpool1d_gelu_kernel[grid](x, out, N, C, L, Lp, BLK=BLK)
        return out
