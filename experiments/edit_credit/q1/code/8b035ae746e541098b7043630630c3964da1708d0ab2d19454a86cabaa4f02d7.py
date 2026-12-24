import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (PyTorch semantics), applied elementwise:
#     out = hardsigmoid( mish(x) / 2 )
# where
#     mish(x)       = x * softplus(x) = x * log(1 + exp(x))
#     hardsigmoid(t) = clamp( 0.5 + t/6 , 0 , 1 )   (PyTorch default slope=1/6, offset=0.5)
#
# NOTE: the "/2" divides the Mish OUTPUT, not the Mish input.  Applying the
# scale to the input instead (mish(x/2)) yields a different, incorrect result
# (~0.877 instead of ~0.495 for large-negative x).  Keep the scale on the output.
@triton.jit
def _mish_hardsigmoid_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Loop tiles over the flattened tensor with a fixed program count.
    while tl.max(offs) < n_elements:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        # mish(x) = x * softplus(x) = x * log(1 + exp(x)).
        # fp32 math matches the reference closely; tl.log1p is unavailable here.
        mish = x * tl.log(1.0 + tl.exp(x))
        # hardsigmoid(mish/2) = clamp(0.5 + mish/12, 0, 1)
        y = 0.5 + mish * (1.0 / 12.0)
        y = tl.maximum(0.0, tl.minimum(1.0, y))
        tl.store(y_ptr + offs, y, mask=mask)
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
