import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_gelu_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    # fp32 square (matches torch.pow(x,2) fp32 chain).
    x = tl.load(X + offs, mask=mask)
    x2 = x * x

    # Exact GELU in fp64 to match torch's fp64-CUDA-erf golden (CANN's fp32 erf
    # is only ~1e-5 abs accurate). Inputs bounded (~|x2|<=10), so fp64 is exact
    # here; cast back to fp32 for the store. No cancellation, no tf32.
    x2f = x2.to(tl.float64)
    erf_x2 = tl.math.erf(x2f * 0.70710678118654752440084436210485)
    y = 0.5 * x2f * (1.0 + erf_x2)
    tl.store(Y + offs, y.to(x.dtype), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _pow_gelu_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
