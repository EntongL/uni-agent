import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minimum_where_kernel(x1_ptr, x2_ptr, t1_ptr, t2_ptr, out1_ptr, out2_ptr,
                          numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x1 = tl.load(x1_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    out1 = tl.minimum(x1, t1)
    tl.store(out1_ptr + offs, out1, mask=mask)

    x2 = tl.load(x2_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    out2 = tl.where(x2 > 0, x2, t2)
    tl.store(out2_ptr + offs, out2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))

    def forward(self, x1, x2):
        numel = x1.numel()
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _minimum_where_kernel[grid](
            x1, x2, self.tensor1, self.tensor2, out1, out2, numel,
            BLOCK=BLOCK,
        )
        return out1, out2
