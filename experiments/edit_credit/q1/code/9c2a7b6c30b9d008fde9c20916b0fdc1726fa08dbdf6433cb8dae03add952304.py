import torch
import triton
import triton.language as tl


@triton.jit
def _sort_rows_bitonic_kernel(X_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    """In-place ascending bitonic sort of each row of length N (N power of 2).

    All compare-exchanges read fresh from global memory so the tile state is
    always consistent between stages.
    """
    row_id = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = X_ptr + row_id * N

    # Bitonic sort network:
    #   for k in 2,4,8,...,N:
    #     for j in k/2, k/4, ..., 1:
    #       compare-exchange pairs (i, i^j) for all i, with direction set by
    #       the containing k-block parity.
    k = 2
    while k <= N:
        j = k // 2
        while j >= 1:
            partner = offs ^ j
            xv = tl.load(base + offs, mask=mask)
            xj = tl.load(base + partner, mask=mask)
            # direction: even k-blocks ascending, odd descending
            block_id = offs // k
            asc = (block_id % 2) == 0
            offs_low = (offs & j) == 0
            mn = tl.minimum(xv, xj)
            mx = tl.maximum(xv, xj)
            # lower index of the pair (offs_low True) receives mn when asc, mx when desc
            val = tl.where(asc, tl.where(offs_low, mn, mx),
                           tl.where(offs_low, mx, mn))
            tl.store(base + offs, val, mask=mask)
            j = j // 2
        k = k * 2


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        ndim = x.dim()
        if dim != ndim - 1:
            x = x.movedim(dim, ndim - 1)
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        x2 = x.reshape(M, N)
        out = x2.clone()

        Np = _next_pow2(N)
        BLOCK_SIZE = max(Np, 2)
        grid = (M,)
        _sort_rows_bitonic_kernel[grid](out, M, N, BLOCK_SIZE=BLOCK_SIZE)

        res = out.reshape(shape)
        if dim != ndim - 1:
            res = res.movedim(ndim - 1, dim)
        return res
