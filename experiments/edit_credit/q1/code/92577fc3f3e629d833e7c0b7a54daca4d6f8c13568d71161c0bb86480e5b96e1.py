import torch
import triton
import triton.language as tl


@triton.jit
def _affine_kernel(x_ptr, a_ptr, b_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Reference operator computed in Triton: out = (x - a) * b.
    # Fixed grid of 256 programs; each program strides its contiguous flat
    # range by tl.num_programs(0), looping tiles of BLOCK_SIZE elements.
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    offs = tl.arange(0, BLOCK_SIZE)
    base = tl.program_id(0) * BLOCK_SIZE
    for start in range(base, n, tl.num_programs(0) * BLOCK_SIZE):
        mask = (start + offs) < n
        x = tl.load(x_ptr + start + offs, mask=mask)
        res = (x - a) * b
        tl.store(out_ptr + start + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def forward(self, x):
        # The affine op (x - a) * b is computed in Triton for the tensor
        # operands. Contiguous input x -> contiguous flat output of the same
        # total element count, matching the reference result bit-for-bit.
        xc = x.contiguous()
        n = xc.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        y = torch.empty(n, dtype=xc.dtype, device=xc.device)
        _affine_kernel[grid](xc, self.a, self.b, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
