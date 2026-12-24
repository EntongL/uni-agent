import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       sx0, sx1, sx2, sx3,
                       so0, so1, so2, so3,
                       N, K, M, L, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    total = N * K * M * L
    mask = offs < total

    l = offs % L
    m = (offs // L) % M
    k = (offs // (L * M)) % K
    n = offs // (L * M * K)

    idx = tl.load(IDX + n * so0 + k * so1 + m * so2 + l * so3, mask=mask)
    xoff = n * sx0 + idx * sx1 + m * sx2 + l * sx3
    val = tl.load(X + xoff, mask=mask) * 2.0
    tl.store(OUT + n * so0 + k * so1 + m * so2 + l * so3, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        N, D, M, L = x.shape
        K = indices.shape[1]
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device)

        sx0, sx1, sx2, sx3 = x.stride()
        so0, so1, so2, so3 = out.stride()
        total = N * K * M * L

        BLOCK_SIZE = 256
        grid = ((total + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _mul_gather_kernel[grid](
            x, indices, out,
            sx0=sx0, sx1=sx1, sx2=sx2, sx3=sx3,
            so0=so0, so1=so1, so2=so2, so3=so3,
            N=N, K=K, M=M, L=L, BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
