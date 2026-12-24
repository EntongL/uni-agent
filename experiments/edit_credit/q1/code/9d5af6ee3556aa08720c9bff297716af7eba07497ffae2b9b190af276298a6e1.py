import torch
import triton
import triton.language as tl


@triton.jit
def _cos_minimum_kernel(X, Y, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_elements
    x = tl.load(X + offsets, mask=mask)
    y = tl.load(Y + offsets, mask=mask)
    cos_x = tl.cos(x)
    result = tl.minimum(cos_x, y)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        out = torch.empty_like(input1)
        total_elements = out.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_elements, BLOCK_SIZE),)
        _cos_minimum_kernel[(grid,)](input1, input2, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
