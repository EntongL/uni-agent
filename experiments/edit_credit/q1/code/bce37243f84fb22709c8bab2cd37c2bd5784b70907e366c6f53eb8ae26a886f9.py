import torch
import triton
import triton.language as tl


@triton.jit
def _neg_div_kernel(X, Y, n_elements, divisor, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = -x / divisor
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_div_kernel[grid](x, y, n_elements, self.divisor, BLOCK_SIZE=BLOCK_SIZE)
        return y
