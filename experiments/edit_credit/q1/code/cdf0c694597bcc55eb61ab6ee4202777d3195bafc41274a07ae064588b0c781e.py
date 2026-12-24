import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(X, T1, T2, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t1 = tl.load(T1 + offs, mask=mask)
    t2 = tl.load(T2 + offs, mask=mask)
    eq = (x == t1)
    eq_f = eq.to(t2.dtype)
    res = tl.minimum(eq_f, t2)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x, dtype=self.tensor2.dtype)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _eq_min_kernel[grid](x, self.tensor1, self.tensor2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
