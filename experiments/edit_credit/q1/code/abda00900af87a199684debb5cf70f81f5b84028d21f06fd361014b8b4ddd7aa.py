import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: (batch, 3, 64, 64) -> prod over dim=1 (the 3)
    # each program handles one batch element's (64,64) output
    batch = tl.program_id(0)
    # load the 3 slices of (64,64) and multiply
    # x layout: (batch, 3, 64, 64), so element (b, i, r, c) at offset b*3*64*64 + i*64*64 + r*64 + c
    plane = 64 * 64
    # compute product over the 3 planes for all (64,64) elements
    offs = tl.arange(0, BLOCK)
    # total elements per batch = 4096, use BLOCK=4096
    prod = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(3):
        vals = tl.load(x_ptr + batch * 3 * plane + i * plane + offs)
        if i == 0:
            prod = vals
        else:
            prod = prod * vals
    # now xor with other (64,64)
    other_vals = tl.load(other_ptr + offs).to(tl.int64)
    result = tl.bitwise_xor(prod.to(tl.int64), other_vals).to(tl.float32)
    tl.store(out_ptr + batch * plane + offs, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 64, 64), dtype=torch.float32, device=x.device)
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, 64 * 64, BLOCK=4096)
        return out
