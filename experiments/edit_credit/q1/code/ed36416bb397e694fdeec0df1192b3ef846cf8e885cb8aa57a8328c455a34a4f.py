import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _minimum_where_kernel(x1_ptr, t1_ptr, x2_ptr, t2_ptr, out1_ptr, out2_ptr,
                          n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    x1 = tl.load(x1_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    x2 = tl.load(x2_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)

    o1 = tl.minimum(x1, t1)
    o2 = tl.where(x2 > 0, x2, t2)

    tl.store(out1_ptr + offs, o1, mask=mask)
    tl.store(out2_ptr + offs, o2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()

        out1 = torch.empty_like(x1)
        out2 = torch.empty_like(x2)

        n_elements = x1.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _minimum_where_kernel[grid](x1, t1, x2, t2, out1, out2, n_elements,
                                    BLOCK_SIZE=BLOCK_SIZE)
        return out1, out2
