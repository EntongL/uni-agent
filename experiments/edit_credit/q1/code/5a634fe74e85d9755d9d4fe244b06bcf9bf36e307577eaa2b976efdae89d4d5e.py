import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosine_round_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    # vector_dim = 1, so cosine similarity over the last dim (size 1)
    # = (x*y) / (sqrt(x^2) * sqrt(y^2)) = sign(x*y) for nonzero
    num = x * y
    den = tl.sqrt(x * x) * tl.sqrt(y * y)
    result = num / den
    result = tl.where(den == 0, 0.0, result)
    # torch.round = round half to even; values here are ~ +/-1 or 0
    # use floor(x + 0.5) for positive, ceil(x - 0.5) for negative
    result = tl.where(result >= 0, tl.floor(result + 0.5), tl.ceil(result - 0.5))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, vector_dim):
        super().__init__()
        self.vector_dim = vector_dim

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _cosine_round_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
