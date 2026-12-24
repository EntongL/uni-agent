import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(X, T1, T2, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(X + offs, mask=mask)
    t1 = tl.load(T1 + offs, mask=mask)
    t2 = tl.load(T2 + offs, mask=mask)
    eq = tl.where(x == t1, 1.0, 0.0)
    out = tl.minimum(eq, t2)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x, dtype=x.dtype)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _eq_min_kernel[grid](x, self.tensor1, self.tensor2, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
