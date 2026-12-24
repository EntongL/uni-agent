import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_sum_kernel(x_ptr, condition_ptr, input_ptr, out_ptr, N, BLOCK: tl.constexpr):
    total = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        cond = tl.load(condition_ptr + offs, mask=mask, other=0.0)
        inp = tl.load(input_ptr + offs, mask=mask, other=0.0)
        result = tl.where(x > cond, x, inp)
        total += result
    tl.store(out_ptr, tl.sum(total))


class ModelNew(nn.Module):
    def __init__(self, condition_shape, input_shape):
        super().__init__()
        self.condition = nn.Parameter(torch.randn(condition_shape))
        self.input = nn.Parameter(torch.randn(input_shape))

    def forward(self, x):
        N = x.shape[0]
        BLOCK = 256
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _where_sum_kernel[(1,)](x, self.condition, self.input, out, N, BLOCK=BLOCK)
        return out
