import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(X, Out, div_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    div = tl.full((), div_value, dtype=tl.float32)
    y = x / div
    # IEEE NaN is the only value that is not equal to itself.
    res = (y != y)
    tl.store(Out + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = float(div_value)

    def forward(self, x):
        out = torch.empty_like(x, dtype=torch.bool)
        n = x.numel()
        if n == 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _div_isnan_kernel[grid](x, out, self.div_value, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
