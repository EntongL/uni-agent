import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: (batch, 3, 64, 64) -> prod over dim=1 (the 3)
    # each program handles one batch element's (64,64) output
    batch = tl.program_id(0)
    # load the 3 slices of (64,64)
    # total elements per batch = 64*64 = 4096
    offs = tl.arange(0, BLOCK)
    # product over dim=1
    acc = tl.load(x_ptr + batch * 3 * 4096 + offs * 1)  # slice 0
    # actually need to load 3 slices and multiply
    # slice i is at offset (batch*3 + i) * 4096
    s0 = tl.load(x_ptr + (batch * 3 + 0) * 4096 + offs)
    s1 = tl.load(x_ptr + (batch * 3 + 1) * 4096 + offs)
    s2 = tl.load(x_ptr + (batch * 3 + 2) * 4096 + offs)
    prod = s0 * s1 * s2
    # convert to int64, xor with other, convert back to float32
    prod_int = prod.to(tl.int64)
    other_val = tl.load(other_ptr + offs).to(tl.int64)
    result = tl.bitwise_xor(prod_int, other_val)
    tl.store(out_ptr + batch * 4096 + offs, result.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, 4096, BLOCK=4096)
        return out
