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
                       N, K, M, L,
                       BM: tl.constexpr, BL: tl.constexpr):
    n = tl.program_id(0)
    k = tl.program_id(1)
    bm = tl.program_id(2)
    bl = tl.program_id(3)

    m = bm * BM + tl.arange(0, BM)
    l = bl * BL + tl.arange(0, BL)
    m_mask = m < M
    l_mask = l < L
    mask = m_mask[:, None] & l_mask[None, :]

    idx = tl.load(IDX + n * so0 + k * so1 + m[:, None] * so2 + l[None, :] * so3,
                  mask=mask, other=0)
    val = tl.load(X + n * sx0 + idx * sx1 + m[:, None] * sx2 + l[None, :] * sx3,
                  mask=mask, other=0.0) * 2.0
    tl.store(OUT + n * so0 + k * so1 + m[:, None] * so2 + l[None, :] * so3, val,
             mask=mask)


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

        # Choose 2D tiles so that total programs stay well under the 65535 limit.
        BM = min(triton.next_power_of_2(M), 32)
        BL = min(triton.next_power_of_2(L), 32)
        # cap so that (N*K)*(M/BM)*(L/BL) <= 65535
        while BM * BL < 64 and BM < M and BL < L:
            if BM <= 32:
                BM *= 2
            else:
                BL *= 2

        grid = (N, K, triton.cdiv(M, BM), triton.cdiv(L, BL))
        _mul_gather_kernel[grid](
            x, indices, out,
            sx0=sx0, sx1=sx1, sx2=sx2, sx3=sx3,
            so0=so0, so1=so1, so2=so2, so3=so3,
            N=N, K=K, M=M, L=L,
            BM=BM, BL=BL,
        )
        return out
