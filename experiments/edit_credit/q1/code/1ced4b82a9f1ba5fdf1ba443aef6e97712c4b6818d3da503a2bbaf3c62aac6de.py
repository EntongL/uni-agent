import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_hardswish_kernel(X_ptr, OUT_ptr, n_elements,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    a = tl.abs(x)
    # Hardswish(a) = a * relu6(a + 3) / 6
    relu6 = tl.minimum(tl.maximum(a + 3.0, 0.0), 6.0)
    y = a * relu6 / 6.0
    tl.store(OUT_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _abs_hardswish_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
