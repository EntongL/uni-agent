import torch
import triton
import triton.language as tl


@triton.jit
def _ge_mul_kernel(X, Out, threshold, multiplier, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ge = (x >= threshold).to(x.dtype)
    result = ge * multiplier
    tl.store(Out + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold, multiplier):
        super().__init__()
        self.threshold = threshold
        self.multiplier = multiplier

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_mul_kernel[grid](x, out, self.threshold, self.multiplier, n_elements,
                             BLOCK_SIZE=BLOCK_SIZE)
        return out
