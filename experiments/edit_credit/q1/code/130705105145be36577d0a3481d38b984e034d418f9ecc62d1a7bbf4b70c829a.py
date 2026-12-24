import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_acc(x):
    # High-accuracy erf (A&S 7.1.26 form), abs err <= ~1.5e-7 over the range.
    # Used because the backend tl.erf lowering did not meet the 1.2e-5 GELU tol.
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    # polynomial in t
    p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
          - 0.284496336) * t + 0.254829592) * t
    # 1 - p * exp(-x^2)
    erfx = 1.0 - p * tl.exp(-x * x)
    # clamp to [-1, 1] for large |x| (numerically erfx -> 1)
    erfx = tl.minimum(tl.maximum(erfx, -1.0), 1.0)
    return tl.where(x >= 0, erfx, -erfx)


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
    mask = offs_l < Lp
    # AvgPool1d(kernel_size=2, stride=2): out[o] = (x[2o] + x[2o+1]) / 2
    in_idx0 = 2 * offs_l
    in_idx1 = 2 * offs_l + 1

    base = (pid_n * C + pid_c) * L

    x0 = tl.load(x_ptr + base + in_idx0, mask=mask)
    x1 = tl.load(x_ptr + base + in_idx1, mask=mask)
    avg = (x0 + x1) * 0.5

    # nn.GELU() default approximation='none' -> exact erf form:
    # 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.70710678118654752440
    e = _erf_acc(avg * inv_sqrt2)
    res = 0.5 * avg * (1.0 + e)

    obase = (pid_n * C + pid_c) * Lp
    tl.store(out_ptr + obase + offs_l, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        Lp = (L - 2) // 2 + 1
        out = torch.empty((N, C, Lp), device=x.device, dtype=x.dtype)

        BLK_L = triton.next_power_of_2(Lp)
        grid = (C, N)
        _avgpool1d_gelu_kernel[grid](
            x, out, N, C, L, Lp,
            BLK_L=BLK_L,
        )
        return out
