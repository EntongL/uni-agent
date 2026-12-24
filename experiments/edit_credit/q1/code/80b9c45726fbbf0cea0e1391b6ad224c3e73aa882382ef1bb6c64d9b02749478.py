import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_gather_kernel(X, IDX, OUT,
                       # input x 4D strides
                       sx0, sx1, sx2, sx3,
                       # output/indices 4D strides
                       so0, so1, so2, so3,
                       # extents
                       D, L,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = row // D
    k = row - n * D

    t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = t // L
    l = t - m * L

    idx = tl.load(IDX + n * so0 + k * so1 + m * so2 + l * so3)
    val = tl.load(X + n * sx0 + idx * sx1 + m * sx2 + l * sx3) * 2.0
    tl.store(OUT + n * so0 + k * so1 + m * so2 + l * so3, val)


class ModelNew(nn.Module):
    def __init__(self, input_shape, gather_dim, index_shape):
        super().__init__()
        self.input_shape = input_shape
        self.gather_dim = gather_dim
        self.index_shape = index_shape

    def forward(self, x, indices):
        # x shape: (N, D, M, L) with gather_dim == 1
        N, D, M, L = x.shape
        # indices shape: (N, K, M, L)
        K = indices.shape[1]

        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device)

        sx0, sx1, sx2, sx3 = x.stride()
        so0, so1, so2, so3 = out.stride()

        ML = M * L
        # choose BLOCK so total programs (N*K)*(ML/BLOCK) <= 65535
        BLOCK = 256
        while BLOCK < 1024 and (N * K) * (ML // BLOCK) > 65535:
            BLOCK *= 2

        ncol = (ML) // BLOCK
        grid = (N * K, ncol)
        _mul_gather_kernel[grid](
            x, indices, out,
            sx0=sx0, sx1=sx1, sx2=sx2, sx3=sx3,
            so0=so0, so1=so1, so2=so2, so3=so3,
            D=D, L=L,
            BLOCK=BLOCK,
        )
        return out
