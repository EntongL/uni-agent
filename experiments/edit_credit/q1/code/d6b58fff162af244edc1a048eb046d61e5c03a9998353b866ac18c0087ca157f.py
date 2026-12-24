import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    # Load the full M x N tile in row-major layout: tile[m, n] = x[m, n]
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :], mask=mask, other=0.0)

    # Inclusive cumsum along dim 0 (rows)
    cs = tl.cumsum(x, axis=0)

    # Manual ascending sort along dim 0 (rows) via insertion sort.
    # tl.sort has no axis kwarg on this backend and transposed stores are
    # rejected, so sort the [m, n] tile directly along axis 0.
    # Use 1D masks (shape [BM]) which broadcast cleanly against [BM, BN].
    zero = tl.zeros_like(cs)
    for i in tl.static_range(1, BLOCK_M):
        row_i = tl.sum(tl.where(offs_m == i, cs, zero), axis=1)
        less = tl.sum(tl.where(offs_m < i, cs < row_i[None, :], zero), axis=1)
        rank = tl.sum(tl.where(offs_m == i, less, zero), axis=1)
        row_rank = tl.sum(tl.where(offs_m == rank, cs, zero), axis=1)
        cs = tl.where(offs_m == i, row_rank, cs)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], cs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_sort_kernel[(1,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
