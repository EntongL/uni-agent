import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(x_ptr, out_ptr, N_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * x
    # GELU (erf form): 0.5 * y * (1 + erf(y / sqrt(2)))
    result = 0.5 * y * (1 + tl.math.erf(y / tl.math.sqrt(2)))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(N, BLOCK),)
        _pow_gelu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
