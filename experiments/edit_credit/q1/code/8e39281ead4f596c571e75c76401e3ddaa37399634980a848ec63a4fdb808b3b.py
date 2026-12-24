import torch
import torch.nn as nn
import triton
import triton.language as tl


# Affine transform:  out = (x - a) * b
# a and b are 0-dim scalar tensors (float32).  x is an arbitrary-rank tensor.
#
# The whole operator is implemented in a single Triton kernel.  One program
# reads the two scalar parameters from memory (pointer loads -> scalar values)
# and then tiles over x with a runtime loop, applying the affine transform and
# writing the result back.  No Python/PyTorch arithmetic is used for the math.


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    # Load the scalar parameters from memory as scalar Triton values.
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)

    base = tl.program_id(0) * BLOCK_SIZE
    for off in range(0, numel, BLOCK_SIZE):
        offs = base + off + tl.arange(0, BLOCK_SIZE)
        mask = offs < numel
        v = tl.load(x_ptr + offs, mask=mask)
        r = (v - a) * b
        tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        numel = x.numel()
        out = torch.empty_like(x)

        # BLOCK_SIZE must be a power of two for tl.arange.  Pick 128, or 1 if
        # the tensor has fewer than 128 elements.  The runtime loop inside the
        # kernel tiles over the full element count regardless of numel, so this
        # stays correct for any rank/size.
        if numel >= 128:
            BLOCK_SIZE = 128
        else:
            BLOCK_SIZE = 1

        grid = (1,)
        _affine_kernel[grid](x, self.a, self.b, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
