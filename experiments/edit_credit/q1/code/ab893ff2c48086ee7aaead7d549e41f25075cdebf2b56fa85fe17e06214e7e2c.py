import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_minimum_kernel(X, T1, T2, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    t1 = tl.load(T1 + offs, mask=mask)
    t2 = tl.load(T2 + offs, mask=mask)
    # torch.minimum(torch.eq(x, t1), t2): eq -> float 1.0/0.0, then float minimum.
    # eq-True (eqf=1.0) -> 1.0 ; eq-False (eqf=0.0) -> min(0.0, t2)
    eqf = tl.where(x == t1, 1.0, 0.0)
    res = tl.minimum(eqf, t2)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        x = x.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _eq_minimum_kernel[grid](x, t1, t2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
