import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_where_kernel(X1, X2, T1, T2, OUT1, OUT2,
                       n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x1 = tl.load(X1 + offsets, mask=mask)
    t1 = tl.load(T1 + offsets, mask=mask)
    x2 = tl.load(X2 + offsets, mask=mask)
    t2 = tl.load(T2 + offsets, mask=mask)
    out1 = tl.minimum(x1, t1)
    out2 = tl.where(x2 > 0, x2, t2)
    tl.store(OUT1 + offsets, out1, mask=mask)
    tl.store(OUT2 + offsets, out2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))

    def forward(self, x1, x2):
        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)
        n_elements = x1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _min_where_kernel[grid](x1, x2, self.tensor1, self.tensor2,
                                out1, out2, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
