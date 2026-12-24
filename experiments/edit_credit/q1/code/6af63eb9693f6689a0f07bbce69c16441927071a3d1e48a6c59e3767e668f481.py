import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_min_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, n,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)

    eq = (x == t1).to(t2.dtype)
    out = tl.minimum(eq, t2)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _eq_min_kernel[grid](x, self.tensor1, self.tensor2, out, n,
                             BLOCK_SIZE=BLOCK_SIZE)
        return out
