import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _eq_minimum_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                       n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    t1 = tl.load(t1_ptr + offs, mask=mask)
    t2 = tl.load(t2_ptr + offs, mask=mask)
    eq = (x == t1)
    # eq is bool; minimum(eq, t2) -> eq cast to float then min
    eqf = eq.to(t2.dtype)
    res = tl.minimum(eqf, t2)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(*tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(*tensor2_shape))

    def forward(self, x):
        x = x.contiguous()
        t1 = self.tensor1.contiguous()
        t2 = self.tensor2.contiguous()
        out = torch.empty_like(t2, dtype=t2.dtype)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (256,)
        _eq_minimum_kernel[grid](x, t1, t2, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out


tensor1_shape = (128, 1024)
tensor2_shape = (128, 1024)


def get_inputs():
    return [torch.randn(*tensor1_shape)]


def get_init_inputs():
    return [tensor1_shape, tensor2_shape]
