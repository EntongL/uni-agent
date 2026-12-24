import torch
import triton
import triton.language as tl


@triton.jit
def _log2_remainder_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    l2 = tl.math.log2(x)
    r = l2 - tl.floor(l2 / 2.0) * 2.0
    tl.store(Y + offsets, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _log2_remainder_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
