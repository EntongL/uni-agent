import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, out_ptr,
    N, C, L,
    Lp,  # output length = (L - 2)//2 + 1
    ONE_OVER_SQRT2: tl.constexpr,
    BLK_L: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_l = tl.arange(0, BLK_L)
    mask = offs_l < Lp
    # each output index o maps to input 2*o and 2*o+1
    in_idx0 = 2 * offs_l
    in_idx1 = 2 * offs_l + 1

    base = (pid_n * C + pid_c) * L

    x0 = tl.load(x_ptr + base + in_idx0, mask=mask)
    x1 = tl.load(x_ptr + base + in_idx1, mask=mask)
    avg = 0.5 * (x0 + x1)

    # nn.GELU() default approximation='none' -> exact erf form:
    # 0.5 * x * (1 + erf(x / sqrt(2)))
    e = tl.erf(avg * ONE_OVER_SQRT2)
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

        ONE_OVER_SQRT2 = 0.7071067811865476
        BLK_L = triton.next_power_of_2(Lp)
        grid = (C, N)
        _avgpool1d_gelu_kernel[grid](
            x, out, N, C, L, Lp,
            ONE_OVER_SQRT2=ONE_OVER_SQRT2, BLK_L=BLK_L,
        )
        return out
