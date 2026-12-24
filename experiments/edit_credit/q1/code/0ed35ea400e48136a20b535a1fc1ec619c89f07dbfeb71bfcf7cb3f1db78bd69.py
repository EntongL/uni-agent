import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # GELU tanh approximation (matches torch.nn.GELU() default)
    c = 0.7978845608028654
    sqrt2_over_sqrt_pi = 0.7978845608028654
    inner = c * (x + 0.044715 * x * x * x)
    t = tl.exp(-2.0 * inner)
    tanh_val = (1.0 - t) / (1.0 + t)
    gelu = 0.5 * x * (1.0 + tanh_val)

    # sigmoid
    y = 1.0 / (1.0 + tl.exp(-gelu))

    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
