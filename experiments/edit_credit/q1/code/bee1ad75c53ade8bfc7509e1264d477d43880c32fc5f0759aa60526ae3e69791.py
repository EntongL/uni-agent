import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_expm1_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    # Single small tensor per rollout: launch enough programs to cover it.
    # Elementwise chain exactly mirroring reference: y = expm1(ceil(x)).
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X + offsets, mask=mask, other=0.0)
    xc = tl.ceil(x)
    # expm1(t) == exp(t) - 1 ; inputs are ceil-ed (integer-valued) so this
    # matches torch.expm1 within float32 rounding.
    e = tl.exp(xc)
    y = e - 1.0
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        # Mirror reference init signature; keep an inert parameter so nn.Module
        # state/device-transfer behaves identically. Not used in forward math.
        self.tensor = nn.Parameter(torch.randn(tuple(tensor_shape)))

    def forward(self, x):
        xf = x.contiguous()
        yf = torch.empty_like(xf)
        n_elements = xf.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ceil_expm1_kernel[grid](xf, yf, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return yf


# Reference-compatible entry points for KernelGYM host scaffolding.
tensor_shape = getattr(torch, "_kernelgym_dummy_shape", (10, 10))


def get_init_inputs():
    return [(10, 10)]


def get_inputs():
    return [torch.randn(10, 10)]
