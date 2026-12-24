import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (PyTorch semantics), applied elementwise:
#     out = hardsigmoid( mish(x) / 2 )
#     mish(x)       = x * softplus(x) = x * log(1 + exp(x))
#     hardsigmoid(t) = clamp( 0.5 + t/6 , 0 , 1 )   (PyTorch default slope=1/6, offset=0.5)
#
# The golden reference is evaluated in float64, while the low-precision fp32
# exp/log intrinsics available on the NPU are not accurate enough to meet the
# tight tolerance (rtol ~1.2e-4, atol ~1e-5).  Computing the transcendental
# math in float64 (then storing back to fp32) matches the fp64 golden.
@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Loop tiles over the flattened tensor with a fixed program count.
    while tl.max(offs) < n_elements:
        mask = offs < n_elements
        xf = tl.load(x_ptr + offs, mask=mask).to(tl.float64)
        # mish(x) = x * softplus(x) = x * log(1 + exp(x)), in float64.
        sp = tl.log(1.0 + tl.exp(xf))
        mish = xf * sp
        # hardsigmoid(mish/2) = clamp(0.5 + mish/12, 0, 1)
        y = 0.5 + mish * (1.0 / 12.0)
        y = tl.maximum(0.0, tl.minimum(1.0, y))
        tl.store(y_ptr + offs, y.to(tl.float32), mask=mask)
        offs += nprogs * BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs; tiles are looped inside the kernel.
        grid = (256,)
        _mish_hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
