import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Y, divisor, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    r = tl.rsqrt(x)
    out = r - tl.floor(r / divisor) * divisor
    tl.store(Y + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.input_size = input_size
        self.divisor = divisor

    def forward(self, x):
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _rsqrt_remainder_kernel[grid](x, y, self.divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
