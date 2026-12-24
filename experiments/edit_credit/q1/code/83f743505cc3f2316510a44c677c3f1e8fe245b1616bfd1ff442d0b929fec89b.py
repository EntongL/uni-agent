import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(x_ptr, idx_ptr, out_ptr,
                        dim1, dim2, dim3,
                        BLOCK: tl.constexpr):
    # out shape: (dim0, N, dim2, dim3) where N = idx dim1
    # x shape:   (dim0, dim1, dim2, dim3)
    # gather along axis 1
    pid = tl.program_id(0)
    # total output elements along (dim2, dim3) per (dim0, n)
    inner = dim2 * dim3
    # grid over (dim0 * N * ceil(inner/BLOCK))
    # We'll flatten: each program handles one (d0, n, inner_tile)
    inner_tiles = tl.cdiv(inner, BLOCK)
    total = dim1 * N * inner_tiles  # N is idx dim1

    # Actually let's use a simpler scheme: grid over (dim0, N, inner_tiles)
    # but we only have 1D program_id. Let's decompose.
    # Use: pid -> (d0, n, tile)
    # total programs = dim0 * N * inner_tiles

    # We need N (the index dim1). Pass it as a parameter.
    # Let me restructure: pass N as parameter.


@triton.jit
def _mul_gather_kernel2(x_ptr, idx_ptr, out_ptr,
                        D0, D1, D2, D3, N,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    inner = D2 * D3
    inner_tiles = tl.cdiv(inner, BLOCK)
    # decompose pid into (d0, n, tile)
    tile = pid % inner_tiles
    n = (pid // inner_tiles) % N
    d0 = pid // (inner_tiles * N)

    # offset in inner dimension
    inner_off = tile * BLOCK + tl.arange(0, BLOCK)
    inner_mask = inner_off < inner

    # load index: idx shape (D0, N, D2, D3), contiguous
    # idx[d0, n, i2, i3] where inner_off = i2*D3 + i3
    idx_off = (d0 * N + n) * inner + inner_off
    idx_val = tl.load(idx_ptr + idx_off, mask=inner_mask, other=0)

    # load x: x[d0, idx_val, i2, i3]
    # x offset = d0 * D1 * D2 * D3 + idx_val * D2 * D3 + inner_off
    x_off = d0 * D1 * D2 * D3 + idx_val * D2 * D3 + inner_off
    x_val = tl.load(x_ptr + x_off, mask=inner_mask, other=0.0)

    # store out: out[d0, n, i2, i3]
    out_off = (d0 * N + n) * inner + inner_off
    tl.store(out_ptr + out_off, x_val * 2.0, mask=inner_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        out = torch.empty(self.index_shape, device=x.device, dtype=x.dtype)
        D0, D1, D2, D3 = self.input_shape
        N = self.index_shape[1]
        BLOCK = 128
        inner = D2 * D3
        inner_tiles = (inner + BLOCK - 1) // BLOCK
        grid = (D0 * N * inner_tiles,)
        _mul_gather_kernel2[(grid,)](x, indices, out, D0, D1, D2, D3, N, BLOCK=BLOCK)
        return out
