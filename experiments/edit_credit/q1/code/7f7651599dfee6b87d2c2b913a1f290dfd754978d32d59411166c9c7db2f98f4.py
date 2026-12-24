import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU (exact): x * 0.5 * (1 + erf(x / sqrt(2)))
    # Use erf power series for |z| <= 1, and A&S with exp2 for |z| > 1
    # z = x / sqrt(2)
    z = x * 0.70710678118654752440

    abs_z = tl.abs(z)
    sign_z = tl.where(z < 0, -1.0, 1.0)

    # For all ranges, use a high-accuracy rational approximation
    # That avoids tl.exp by using tl.exp2 (which may be a hardware instr)
    # A&S 7.1.26: erf(x) ~ 1 - (a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5) * exp(-x^2)
    # where t = 1/(1 + 0.3275911*x)
    # Replace exp(-x^2) with exp2(-x^2 * 1.4426950408889634)
    LOG2E: tl.constexpr = 1.4426950408889634

    t = 1.0 / (1.0 + 0.3275911 * abs_z)
    t2 = t * t
    t3 = t2 * t
    t4 = t3 * t
    t5 = t4 * t

    # Coefficients for A&S
    a1 = 0.254829592
    a2 = -0.284496337
    a3 = 1.421413741
    a4 = -1.453152027
    a5 = 1.061405429

    poly = a1*t + a2*t2 + a3*t3 + a4*t4 + a5*t5

    # exp(-z^2) via exp2
    neg_z2_log2e = -(abs_z * abs_z) * LOG2E
    exp_neg_z2 = tl.math.exp2(neg_z2_log2e)

    erf_z = sign_z * (1.0 - poly * exp_neg_z2)

    gelu_x = x * 0.5 * (1.0 + erf_z)

    # Hardswish: x * relu6(x + 3) / 6
    shifted = gelu_x + 3.0
    relu6_val = tl.minimum(tl.maximum(shifted, 0.0), 6.0)
    hs = gelu_x * relu6_val * (1.0 / 6.0)

    tl.store(OUT_ptr + offsets, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
