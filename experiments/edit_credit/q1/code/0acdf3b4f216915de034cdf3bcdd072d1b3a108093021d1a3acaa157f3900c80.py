import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                   M, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * N)
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    eq = tl.where(x == t1, 1, 0)
    res = tl.minimum(eq, t2)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        total = M * N
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _eq_min_kernel[grid](x, self.tensor1, self.tensor2, out, M, N, BLOCK_SIZE)
        return out
