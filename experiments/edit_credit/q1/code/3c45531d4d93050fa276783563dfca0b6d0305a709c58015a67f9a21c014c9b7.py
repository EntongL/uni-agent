import torch
import triton
import triton.language as tl


@triton.jit
def _triple_max_kernel(X_IN, SELF_X, Y_IN, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(X_IN + offsets, mask=mask)
    b = tl.load(SELF_X + offsets, mask=mask)
    c = tl.load(Y_IN + offsets, mask=mask)
    m1 = tl.maximum(a, b)
    res = tl.maximum(m1, c)
    tl.store(OUT + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape_x, shape_y):
        super().__init__()
        self.x = torch.nn.Parameter(torch.randn(shape_x))

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 64
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _triple_max_kernel[grid](x, self.x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
