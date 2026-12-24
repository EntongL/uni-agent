import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_hardswish_kernel(X_PTR, OUT_PTR, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_PTR + offsets, mask=mask)
    x_abs = tl.abs(x)
    # Hardswish: x * relu6(x + 3) / 6
    relu6_val = tl.maximum(tl.minimum(x_abs + 3.0, 6.0), 0.0)
    result = x_abs * relu6_val / 6.0

    tl.store(OUT_PTR + offsets, result, mask=mask)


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
