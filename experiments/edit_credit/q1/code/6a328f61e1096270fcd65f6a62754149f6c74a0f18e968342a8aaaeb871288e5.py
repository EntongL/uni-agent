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

    # GELU tanh approximation:
    # gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    # This is nn.GELU(approximate='tanh')
    # Constants in double for precision
    sqrt_2_over_pi_f64 = 1.59576912160573080 * 0.5  # sqrt(2/pi) = 0.7978845608...
    # Actually sqrt(2/pi) = 0.7978845608028654
    c1 = 0.7978845608028654
    c2 = 0.044715

    xf = x.to(tl.float64)
    x3 = xf * xf * xf
    inner = c1 * (xf + c2 * x3)
    # tanh in float64
    # tanh(z) = (exp(2z) - 1) / (exp(2z) + 1)
    two_z = 2.0 * inner
    exp_2z = tl.math.exp(two_z)
    tanh_val = (exp_2z - 1.0) / (exp_2z + 1.0)
    gelu_f64 = 0.5 * xf * (1.0 + tanh_val)
    gelu_x = gelu_f64.to(tl.float32)

    # Hardswish: x * relu6(x + 3) / 6
    gs_plus_3 = gelu_x + 3.0
    relu6_val = tl.minimum(tl.maximum(gs_plus_3, 0.0), 6.0)
    out = gelu_x * relu6_val * (1.0 / 6.0)

    tl.store(OUT_ptr + offsets, out, mask=mask)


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

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
