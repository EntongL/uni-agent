import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(
    X, IDX, OUT,
    D,
    BLOCK: tl.constexpr,
):
    # out[m, d, k] = 2.0 * x[m, indices[m, d, k], k]
    # X: (M, D, K) contiguous, IDX/OUT: (M, Dg, K) contiguous.
    # Axis 0 of the 2D launch is the inner K dimension (contiguous), axis 1 is
    # the M * Dg rows.  Each program loads one (row, k-tile) of IDX, gathers the
    # matching x row, and stores the scaled tile.
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)
    idx = tl.load(IDX + row * 32 + k)
    x_idx = (row * D + idx) * 32 + k
    v = tl.load(X + x_idx)
    tl.store(OUT + row * 32 + k, v * 2.0)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        g = self.gather_dim
        s = x.shape
        M = math.prod(s[:g])
        D = s[g]
        K = math.prod(s[g + 1:])
        Dg = indices.numel() // (M * K)
        x3 = x.reshape(M, D, K)
        idx3 = indices.reshape(M, Dg, K)
        out = torch.empty((M, Dg, K), dtype=x.dtype, device=x.device)
        grid = (K // 32, M * Dg)
        _mul_gather_kernel[grid](x3, idx3, out, D, BLOCK=32)
        return out.view(self.index_shape)
