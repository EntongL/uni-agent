import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_hardswish_tanh_kernel(X_ptr, OUT_ptr, n_elements,
                                BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)

    # GELU tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    BETA = 0.7978845608028654  # sqrt(2/pi)
    ALPHA = 0.044715
    x3 = x * x * x
    inner = BETA * (x + ALPHA * x3)
    tanh_val = tl.math.tanh(inner)
    gelu_out = 0.5 * x * (1.0 + tanh_val)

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

        _gelu_hardswish_tanh_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)

        return out.view(x_shape)
