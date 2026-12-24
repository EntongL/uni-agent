import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kl_div_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    xsq = x * x
    # kl_div(input, target) = target * (log(target) - input)
    # here input == target == xsq
    # result = xsq * (log(xsq) - xsq) = xsq * log(xsq) - xsq^2
    # guard log(0)
    safe = tl.where(xsq > 0, xsq, 1.0)
    result = xsq * (tl.log(safe) - xsq)
    result = tl.where(xsq > 0, result, 0.0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _square_kl_div_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
