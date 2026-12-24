import torch
import triton
import triton.language as tl


@triton.jit
def _max_div2_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offset < n_elements
    x = tl.load(X + block_offset, mask=block_mask)
    y = tl.load(Y + block_offset, mask=block_mask)
    res = tl.maximum(x, y) / 2.0
    tl.store(OUT + block_offset, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _max_div2_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
