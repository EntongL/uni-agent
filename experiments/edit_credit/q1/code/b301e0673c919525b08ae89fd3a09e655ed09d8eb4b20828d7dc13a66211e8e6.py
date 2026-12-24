import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_where_kernel(X1, X2, T1, T2, Y1, Y2, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x1 = tl.load(X1 + offs)
    t1 = tl.load(T1 + offs)
    y1 = tl.minimum(x1, t1)
    tl.store(Y1 + offs, y1)

    x2 = tl.load(X2 + offs)
    t2 = tl.load(T2 + offs)
    y2 = tl.where(x2 > 0, x2, t2)
    tl.store(Y2 + offs, y2)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))

    def forward(self, x1, x2):
        x1c = x1.contiguous()
        x2c = x2.contiguous()
        t1c = self.tensor1.contiguous()
        t2c = self.tensor2.contiguous()
        y1 = torch.empty_like(x1c)
        y2 = torch.empty_like(x2c)
        nelem = x1c.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(nelem, BLOCK_SIZE),)
        _min_where_kernel[grid](x1c, x2c, t1c, t2c, y1, y2, BLOCK_SIZE=BLOCK_SIZE)
        return y1, y2
