import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr, dim1, dim3, TILE_D3: tl.constexpr):
    # x shape: (batch, dim1, dim2, dim3), contiguous.
    # Reduce max over dim1 (axis=1), output shape (batch, 1, dim2, dim3).
    # Grid: (batch * dim2,) -- each program handles one (b, d2) row of dim3 elements.
    # For each of the dim3 elements, reduce max over dim1.
    # dim3=1024, so TILE_D3=1024 covers the whole row.
    pid = tl.program_id(0)
    # pid encodes (b, d2): b = pid // dim2, d2 = pid % dim2
    # But we don't have dim2 here. Let's pass it.
    # Actually, let's just use pid directly.
    # x[b, d1, d2, d3] offset = ((b * dim1 + d1) * dim2 + d2) * dim3 + d3
    # For fixed (b, d2), varying d1 and d3:
    # offset = (b * dim1 * dim2 + d1 * dim2 + d2) * dim3 + d3
    #         = b * dim1 * dim2 * dim3 + d1 * dim2 * dim3 + d2 * dim3 + d3

    # We need dim2 to decode pid. Let's restructure.
    # Actually, let's just pass dim2 as well.
    pass


@triton.jit
def _max_sigmoid_kernel2(x_ptr, out_ptr, dim1, dim2, dim3, TILE_D3: tl.constexpr):
    # x shape: (batch, dim1, dim2, dim3), contiguous.
    # Reduce max over dim1 (axis=1), output shape (batch, 1, dim2, dim3).
    # Grid: (batch * dim2,) -- each program handles one (b, d2) row of dim3 elements.
    pid = tl.program_id(0)
    b = pid // dim2
    d2 = pid % dim2

    # For this (b, d2), we need to compute max over d1 for each d3 in [0, dim3).
    # x[b, d1, d2, d3] offset = (b * dim1 + d1) * dim2 * dim3 + d2 * dim3 + d3
    #                        = b * dim1 * dim2 * dim3 + d1 * dim2 * dim3 + d2 * dim3 + d3

    d3_offsets = tl.arange(0, TILE_D3)
    base = b * dim1 * dim2 * dim3 + d2 * dim3

    result = tl.full([TILE_D3], float('-inf'), dtype=tl.float32)
    for d1 in range(dim1):
        offsets = base + d1 * dim2 * dim3 + d3_offsets
        vals = tl.load(x_ptr + offsets)
        result = tl.maximum(result, vals)

    y = tl.sigmoid(result)
    # out[b, 0, d2, d3] offset = b * dim2 * dim3 + d2 * dim3 + d3
    out_offsets = b * dim2 * dim3 + d2 * dim3 + d3_offsets
    tl.store(out_ptr + out_offsets, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((batch, 1, dim2, dim3), device=x.device, dtype=x.dtype)
        TILE_D3 = 1024
        grid = (batch * dim2,)
        _max_sigmoid_kernel2[grid](x, out, dim1, dim2, dim3, TILE_D3=TILE_D3)
        return out
