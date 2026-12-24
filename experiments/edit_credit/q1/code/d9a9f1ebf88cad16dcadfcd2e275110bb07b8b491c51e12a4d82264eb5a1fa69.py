import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_expm1_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    # expm1(x) = exp(x) - 1
    e = tl.exp(x) - 1.0
    # softplus with beta=1, threshold=20: where(y > 20, y, log1p(exp(y)))
    sp = tl.where(e > 20.0, e, tl.log(1.0 + tl.exp(e)))
    tl.store(OUT + offs, sp, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _softplus_expm1_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
