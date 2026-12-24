import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_approx(x):
    """
    High-precision erf approximation using Abramowitz & Stegun 7.1.26
    with extended coefficients for float32 accuracy.
    Max error ~1.5e-7 for |x| < 6.
    """
    # Sign handling
    sign = tl.where(x < 0, -1.0, 1.0)
    ax = tl.abs(x)

    # A&S 7.1.26: t = 1/(1 + p*x), coefficients
    # This gives |err| < 1.5e-7
    p = 0.3275911
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    t = 1.0 / (1.0 + p * ax)
    # Polynomial: 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    poly = a1 * t + a2 * t * t + a3 * t * t * t + a4 * t * t * t * t + a5 * t * t * t * t * t
    erf_val = 1.0 - poly * tl.exp(-ax * ax)
    erf_val = sign * erf_val

    # Clamp to [-1, 1]
    erf_val = tl.maximum(tl.minimum(erf_val, 1.0), -1.0)
    return erf_val


@triton.jit
def _avgpool1d_gelu_kernel(
    x_ptr, out_ptr,
    N, C, L,
    L_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    block_offsets = block_start + tl.arange(0, BLOCK_SIZE)

    total_out = N * C * L_out
    mask = block_offsets < total_out

    # Decompose flat index into (n, c, o)
    n_idx = block_offsets // (C * L_out)
    remainder = block_offsets % (C * L_out)
    c_idx = remainder // L_out
    o_idx = remainder % L_out

    # Input positions for avgpool1d kernel_size=2, stride=2
    in_base = n_idx * (C * L) + c_idx * L
    pos0 = in_base + 2 * o_idx
    pos1 = in_base + 2 * o_idx + 1

    valid_in = (2 * o_idx + 1) < L
    mask_full = mask & valid_in

    x0 = tl.load(x_ptr + pos0, mask=mask_full, other=0.0)
    x1 = tl.load(x_ptr + pos1, mask=mask_full, other=0.0)

    # AvgPool1d
    avg = (x0 + x1) * 0.5

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = 1.4142135623730951
    z = avg / sqrt2
    erf_val = _erf_approx(z)
    gelu_out = 0.5 * avg * (1.0 + erf_val)

    out_flat = block_offsets
    tl.store(out_ptr + out_flat, gelu_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N, C, L = x.shape
        L_out = L // 2
        out = torch.empty((N, C, L_out), device=x.device, dtype=x.dtype)

        total_out = N * C * L_out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _avgpool1d_gelu_kernel[grid](
            x, out,
            N, C, L, L_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
