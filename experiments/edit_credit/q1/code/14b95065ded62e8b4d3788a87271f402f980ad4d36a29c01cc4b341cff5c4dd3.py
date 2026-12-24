import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(x_ptr, out_ptr, inv_divisor, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    # sigmoid(x) = 1 / (1 + exp(-x))
    e = tl.exp(-x)
    sig = 1.0 / (1.0 + e)
    y = sig * inv_divisor
    tl.store(out_ptr + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor: float):
        super().__init__()
        self.divisor = divisor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = (total_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        _sigmoid_div_kernel[(num_blocks,)](
            x, out, 1.0 / self.divisor, total_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
