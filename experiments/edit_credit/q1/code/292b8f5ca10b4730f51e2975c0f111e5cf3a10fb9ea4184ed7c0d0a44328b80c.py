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

    # Try tanh-based GELU in pure float32 using tl.math.tanh
    # GELU_tanh(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    _sqrt_2_over_pi = 0.7978845608028654
    _0044715 = 0.044715

    x3 = x * x * x
    inner = _sqrt_2_over_pi * (x + _0044715 * x3)
    t = tl.math.tanh(inner)
    gelu_x = 0.5 * x * (1.0 + t)

    # Hardswish: x * relu6(x + 3) / 6
    gs_plus_3 = gelu_x + 3.0
    relu6_val = tl.minimum(tl.maximum(gs_plus_3, 0.0), 6.0)
    out = gelu_x * relu6_val / 6.0

    tl.store(OUT_ptr + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x_flat = x.contiguous().flatten()
        n_elements = x_flat.numel()
        out = torch.empty(x_flat.shape, dtype=x_flat.dtype, device=x_flat.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _gelu_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(x_shape)
