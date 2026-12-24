import torch
import triton
import triton.language as tl


@triton.jit
def _eq_where_clamp_kernel(X, Y, OUT, THRESHOLD, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_off < n_elements
    x = tl.load(X + block_off, mask=mask)
    y = tl.load(Y + block_off, mask=mask)
    equal = (x == y)
    sel = tl.where(equal, x, y)
    res = tl.where(sel < THRESHOLD, sel, THRESHOLD)
    tl.store(OUT + block_off, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_where_clamp_kernel[grid](x, y, out, self.threshold, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
