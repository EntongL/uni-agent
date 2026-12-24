import torch
import triton
import triton.language as tl


@triton.jit
def _neg_div_kernel(X, OUT, NEG_DIVISOR, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    y = x * NEG_DIVISOR
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        neg_divisor = -1.0 / float(self.divisor)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _neg_div_kernel[grid](x, out, neg_divisor, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
