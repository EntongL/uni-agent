import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_sigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x32 = tl.load(X + offsets, mask=mask)
    # promote to fp64 to avoid reduced-precision NPU transcendental / fp32 intermediate rounding
    x = x32.to(tl.float64)
    sqrt2 = 1.41421356237309504880168872420969807856967187537694807412e0
    # exact GELU (nn.GELU default approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))
    erf_x = tl.erf(x / sqrt2)
    gelu = 0.5 * x * (1.0 + erf_x)
    # sigmoid computed in fp64
    neg = tl.exp(-gelu)
    y64 = 1.0 / (1.0 + neg)
    y32 = y64.to(tl.float32)
    tl.store(Y + offsets, y32, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _gelu_sigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
