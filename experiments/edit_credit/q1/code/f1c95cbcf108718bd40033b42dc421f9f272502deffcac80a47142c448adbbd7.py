import torch
import triton
import triton.language as tl


@triton.jit
def _elementwise_max_kernel(X, Y, OUT, total_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles BLOCK_SIZE elements
    offset = pid * BLOCK_SIZE
    mask = offset + tl.arange(0, BLOCK_SIZE) < total_elements
    x = tl.load(X + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    y = tl.load(Y + offset + tl.arange(0, BLOCK_SIZE), mask=mask)
    result = tl.maximum(x, y)
    tl.store(OUT + offset + tl.arange(0, BLOCK_SIZE), result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x, y):
        out = torch.empty_like(x)
        total_elements = x.numel()
        BLOCK_SIZE = 1024
        num_blocks = triton.cdiv(total_elements, BLOCK_SIZE)
        grid = (num_blocks,)
        _elementwise_max_kernel[grid](x, y, out, total_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
