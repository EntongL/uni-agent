import torch
import torch.nn as nn
import triton
import triton.language as tl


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
    in_idx0 = 2 * offs_l
    in_idx1 = 2 * offs_l + 1

    base = (pid_n * C + pid_c) * L

    x0 = tl.load(x_ptr + base + in_idx0, mask=mask)
    x1 = tl.load(x_ptr + base + in_idx1, mask=mask)

    # Promote to float64 for the whole math chain so that the pool sum and the
    # erf/exp transcendental chain are evaluated with double-precision libm on the
    # NPU (fp32 NPU transcendentals are too coarse for the ~1e-5 atol here).
    x0d = x0.to(tl.float64)
    x1d = x1.to(tl.float64)
    avgd = 0.5 * (x0d + x1d)

    # nn.GELU() default approximation='none' -> exact erf form:
    # 0.5 * x * (1 + erf(x / sqrt(2)))
    one_over_sqrt2 = 0.70710678118654752440084436210485
    e = tl.erf(avgd * one_over_sqrt2)
    resd = 0.5 * avgd * (1.0 + e)

    res = resd.to(tl.float32)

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
            x, out, N, C, L, Lp, BLK_L=BLK_L,
        )
        return out
