import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_zs(x):
    """Zelen & Severo approximation for erf(x), max error ~1.5e-7"""
    abs_x = tl.abs(x)
    sign_x = tl.where(x < 0, -1.0, 1.0)

    # t = 1 / (1 + p * |x|)
    p = 0.3275911
    t = 1.0 / (1.0 + p * abs_x)

    # Polynomial via Horner's method:
    # a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5 = t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
    a1 = 0.254829592
    a2 = -0.284496736
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))))

    # erf(x) ≈ sign(x) * (1 - poly * exp(-x^2))
    exp_val = tl.math.exp(-abs_x * abs_x)
    erf_val = sign_x * (1.0 - poly * exp_val)

    # Clamp to [-1, 1]
    erf_val = tl.minimum(tl.maximum(erf_val, -1.0), 1.0)
    return erf_val


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU (exact, erf-based): x * 0.5 * (1 + erf(x / sqrt(2)))
    INV_SQRT2 = 0.7071067811865476
    erf_arg = x * INV_SQRT2
    erf_val = _erf_zs(erf_arg)
    gelu_out = x * 0.5 * (1.0 + erf_val)

    # Hardswish: x * relu6(x + 3) / 6
    hs_in = gelu_out
    relu6_val = tl.maximum(tl.minimum(hs_in + 3.0, 6.0), 0.0)
    hs_out = hs_in * relu6_val / 6.0

    tl.store(OUT_ptr + offsets, hs_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(x_shape)
