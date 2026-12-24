import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: (batch, 3, 64, 64) -> prod over dim=1 (the 3)
    # result shape: (batch, 1, 64, 64), then xor with other (1,64,64)
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles one batch element's (64,64) output
    # output is (64, 64) = 4096 elements
    offs = tl.arange(0, BLOCK)
    # load the 3 slices and compute product
    # x layout: (batch, 3, 64, 64), so for batch b, slice s, element i:
    # offset = b * 3 * 4096 + s * 4096 + i
    base = pid * 3 * 4096
    # load all 3 slices
    v0 = tl.load(x_ptr + base + 0 * 4096 + offs)
    v1 = tl.load(x_ptr + base + 1 * 4096 + offs)
    v2 = tl.load(x_ptr + base + 2 * 4096 + offs)
    prod = v0 * v1 * v2
    # convert to int64, xor with other, convert back to float32
    prod_int = prod.to(tl.int64)
    other_val = tl.load(other_ptr + offs).to(tl.int64)
    result = tl.bitwise_xor(prod_int, other_val).to(tl.float32)
    tl.store(out_ptr + pid * 4096 + offs, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, 4096, BLOCK=4096)
        return out
