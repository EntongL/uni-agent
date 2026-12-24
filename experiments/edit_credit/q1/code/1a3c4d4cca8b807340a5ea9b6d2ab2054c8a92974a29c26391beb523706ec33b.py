import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    # Abramowitz & Stegun / tanh-based high-accuracy erf approximation
    # Use the standard rational approximation for erf
    t = 1.0 / (1.0 + 0.3275911 * tl.abs(x))
    # polynomial
    poly = t * (0.254829592
                + t * (-0.284496337
                       + t * (1.421413741
                              + t * (-1.453152027
                                     + t * 1.061405429))))
    erf_val = 1.0 - poly * tl.exp(-x * x)
    erf_val = tl.where(x >= 0, erf_val, -erf_val)
    return erf_val


@triton.jit
def _gelu_exact(x):
    # nn.GELU() default approximation='none' -> exact erf form:
    # 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    e = _erf_approx(x * (1.0 / sqrt2))
    return 0.5 * x * (1.0 + e)


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, out_ptr,
    N, C, L,
    Lp,  # output length = (L - 2)//2 + 1
    BLK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_l = tl.arange(0, BLK_L)
    # each output index o maps to input 2*o and 2*o+1
    in_idx0 = 2 * offs_l
    in_idx1 = 2 * offs_l + 1

    base = (pid_n * C + pid_c) * L

    x0 = tl.load(x_ptr + base + in_idx0)
    x1 = tl.load(x_ptr + base + in_idx1)
    avg = 0.5 * (x0 + x1)

    res = _gelu_exact(avg)

    obase = (pid_n * C + pid_c) * Lp
    tl.store(out_ptr + obase + offs_l, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        Lp = (L - 2) // 2 + 1
        out = torch.empty((N, C, Lp), device=x.device, dtype=x.dtype)

        # pick block size that covers Lp
        BLK_L = triton.next_power_of_2(Lp)
        # ensure block not exceeding limits; grid over C,N
        grid = (C, N)
        _avgpool1d_gelu_kernel[grid](
            x, out, N, C, L, Lp, BLK_L=BLK_L,
        )
        return out
