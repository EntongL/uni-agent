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
    # Compute erf using Abramowitz & Stegun 7.1.26 (max err ~1.5e-7)
    # erf(z) where z = x / sqrt(2)
    z = x * 0.7071067811865476  # x / sqrt(2)

    sign_z = tl.where(z < 0, -1.0, 1.0)
    az = tl.abs(z)

    # t = 1 / (1 + 0.3275911 * az)
    t = 1.0 / (1.0 + 0.3275911 * az)
    # Polynomial: (((((a1*t - a2)*t + a3)*t - a4)*t + a5)*t)
    # = 1 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496337)*t + 0.254829592)*t)
    poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
              - 0.284496337) * t + 0.254829592) * t)
    erf_z = sign_z * (1.0 - poly * tl.exp(-az * az))

    gelu_x = x * 0.5 * (1.0 + erf_z)

    # Hardswish: x * relu6(x + 3) / 6
    shifted = gelu_x + 3.0
    relu6_val = tl.minimum(tl.maximum(shifted, 0.0), 6.0)
    hs = gelu_x * relu6_val / 6.0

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
