import torch
import triton
import triton.language as tl


@triton.jit
def _cos_minimum_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(x_ptr + block_offset, mask=block_mask)
    y = tl.load(y_ptr + block_offset, mask=block_mask)
    cx = tl.cos(x)
    res = tl.minimum(cx, y)
    tl.store(out_ptr + block_offset, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        output = torch.empty_like(input1)
        n_elements = input1.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_minimum_kernel[(grid,)](input1, input2, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return output
