import torch
import triton
import triton.language as tl


@triton.jit
def _cos_minimum_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements
    a = tl.load(X + block_off, mask=block_mask)
    b = tl.load(Y + block_off, mask=block_mask)
    res = tl.minimum(tl.cos(a), b)
    tl.store(OUT + block_off, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input1, input2):
        output = torch.empty_like(input1)
        n_elements = input1.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _cos_minimum_kernel[grid](input1, input2, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return output
