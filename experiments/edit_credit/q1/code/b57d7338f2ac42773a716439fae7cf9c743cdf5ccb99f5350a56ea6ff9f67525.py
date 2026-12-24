import torch
import triton
import triton.language as tl


@triton.jit
def mul_kernel(x, output, multiplier, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_index = block_offset + tl.arange(0, BLOCK_SIZE)
    block_mask = block_index < n_elements
    x_block = tl.load(x + block_index, mask=block_mask)
    tl.store(output + block_index, x_block * multiplier, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 16
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        mul_kernel[grid](x, output, self.multiplier, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return output
