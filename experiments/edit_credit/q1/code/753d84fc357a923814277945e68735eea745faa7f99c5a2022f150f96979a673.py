import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minimum_where_kernel(x1_ptr, t1_ptr, x2_ptr, t2_ptr, out1_ptr, out2_ptr,
                          numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    a = tl.load(x1_ptr + offs, mask=mask)
    b = tl.load(t1_ptr + offs, mask=mask)
    tl.store(out1_ptr + offs, tl.minimum(a, b), mask=mask)
    c = tl.load(x2_ptr + offs, mask=mask)
    d = tl.load(t2_ptr + offs, mask=mask)
    tl.store(out2_ptr + offs, tl.where(c > 0, c, d), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))

    def forward(self, x1, x2):
        numel = x1.numel()
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        _minimum_where_kernel[grid](
            x1, self.tensor1, x2, self.tensor2, out1, out2, numel,
            BLOCK=BLOCK,
        )
        return out1, out2
