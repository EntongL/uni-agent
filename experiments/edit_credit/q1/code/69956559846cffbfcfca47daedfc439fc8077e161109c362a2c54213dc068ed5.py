import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    # x shape: (batch, 3, 64, 64) -> prod over dim=1 (the 3)
    # each program handles one batch element's (64,64) output
    b = tl.program_id(0)
    # x layout: (batch, 3, 64, 64), so element (b, i, j, k) at offset
    # b * 3 * 64 * 64 + i * 64 * 64 + j * 64 + k
    plane = 64 * 64
    base = b * 3 * plane
    # load the 3 planes and compute product
    # we process the (64,64) output in tiles
    for tile_start in range(0, N, BLOCK_N):
        offs = tile_start + tl.arange(0, BLOCK_N)
        mask = offs < N
        # linear index into (64,64)
        # load 3 values for each output position
        v0 = tl.load(x_ptr + base + 0 * plane + offs, mask=mask, other=0.0)
        v1 = tl.load(x_ptr + base + 1 * plane + offs, mask=mask, other=0.0)
        v2 = tl.load(x_ptr + base + 2 * plane + offs, mask=mask, other=0.0)
        prod_val = v0 * v1 * v2
        # convert to int64, xor with other, convert back to float32
        prod_int = prod_val.to(tl.int64)
        other_val = tl.load(other_ptr + offs, mask=mask, other=0)
        xor_result = tl.bitwise_xor(prod_int, other_val)
        tl.store(out_ptr + b * plane + offs, xor_result.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 64, 64), dtype=torch.float32, device=x.device)
        N = 64 * 64
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, N, BLOCK_N=1024)
        return out
