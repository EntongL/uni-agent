import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_hardswish_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    a = tl.abs(x)
    # Hardswish(a) = a * relu6(a + 3) / 6
    # relu6(a + 3) = clamp(a + 3, 0, 6)
    a_plus_3 = a + 3.0
    relu6_val = tl.minimum(a_plus_3, 6.0)  # a>=0 so a+3>=3>0, no need for max with 0
    result = a * relu6_val / 6.0
    tl.store(OUT_ptr + offsets, result, mask=mask)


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
        _abs_hardswish_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x_shape)
