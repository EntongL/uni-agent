import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    """erf via Zelen & Severo rational approx, max abs err ~1.5e-7."""
    ax = tl.abs(x)
    t = 1.0 / (1.0 + (-0.3275911) * ax)
    # a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5  via Horner: t*(a1+t*(a2+t*(a3+t*(a4+t*a5))))
    r = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf_pos = 1.0 - r * tl.exp(-(ax * ax))
    return tl.where(x >= 0, erf_pos, -erf_pos)


@triton.jit
def _avgpool1d_gelu_kernel(
    X, OUT,
    N, C, L,
    L_out,
    BLOCK_L: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_l_out = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask_out = offs_l_out < L_out

    in_idx0 = 2 * offs_l_out
    in_idx1 = 2 * offs_l_out + 1

    base = X + (pid_n * C + pid_c) * L
    x0 = tl.load(base + in_idx0, mask=mask_out, other=0.0)
    x1 = tl.load(base + in_idx1, mask=mask_out, other=0.0)

    avg = (x0 + x1) * 0.5

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    inv_sqrt2 = 0.7071067811865476
    e = _erf_approx(avg * inv_sqrt2)
    gelu_val = 0.5 * avg * (1.0 + e)

    out_base = OUT + (pid_n * C + pid_c) * L_out
    tl.store(out_base + offs_l_out, gelu_val, mask=mask_out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        L_out = L // 2
        out = torch.empty((N, C, L_out), dtype=x.dtype, device=x.device)

        BLOCK_L = 128
        grid = (N, C, triton.cdiv(L_out, BLOCK_L))
        _avgpool1d_gelu_kernel[grid](x, out, N, C, L, L_out, BLOCK_L=BLOCK_L)
        return out
