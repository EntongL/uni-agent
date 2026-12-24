import torch
import triton
import triton.language as tl


@triton.jit
def _eq_where_floor_kernel(X, Y, OUT, threshold, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = block_offset + tl.arange(0, BLOCK_SIZE)

    x = tl.load(X + block_ptr, mask=block_mask)
    y = tl.load(Y + block_ptr, mask=block_mask)

    equal = x == y
    result = tl.where(equal, x, y)
    result = tl.where(result < threshold, result, threshold)

    tl.store(OUT + block_ptr, result, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        result = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_where_floor_kernel[grid](x, y, result, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return result
