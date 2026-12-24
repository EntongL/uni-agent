import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanhshrink_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    # tanh(x) = (e^(2x) - 1) / (e^(2x) + 1); computed via exp for portability.
    # Numerically stable form avoids overflow for large |x| by splitting sign.
    ax = tl.abs(x)
    # For large ax, e^(-2ax) -> 0, tanh(x) -> sign(x). Use stable exp(-2ax).
    e_neg = tl.exp(-2.0 * ax)
    # tanh(x) = sign(x) * (1 - e^(-2ax)) / (1 + e^(-2ax))
    tanh_pos = (1.0 - e_neg) / (1.0 + e_neg)
    tanh_x = tl.where(x >= 0, tanh_pos, -tanh_pos)
    y = x - tanh_x
    out_ptr = OUT + block_offset
    tl.store(out_ptr, y, mask=block_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _tanhshrink_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
