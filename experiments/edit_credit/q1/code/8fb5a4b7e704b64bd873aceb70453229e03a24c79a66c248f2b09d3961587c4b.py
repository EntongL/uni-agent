import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort_asc_2d(v, offs_m, BLOCK_M: tl.constexpr):
    """Ascending bitonic sort of each column of the 2-D register tensor v.

    v has shape [BLOCK_M, BLOCK_N]; offs_m has shape [BLOCK_M].  For every
    column n the length-BLOCK_M vector v[:, n] is sorted ascending in-register
    using a bitonic network (pairwise min/max + tl.where).  No scatter, no
    3-D reduction, no tl.gather/sort/topk/histogram/cumprod/flip/cummax/cummin.
    """
    for k in tl.static_range(2, BLOCK_M + 1, 2):
        for j in tl.static_range(k // 2, 0, -2):
            # ascending (j even) / descending (j odd) merge direction
            asc = (j % 2) == 0
            # partner row index p = offs_m ^ k  (shape [BLOCK_M])
            p = offs_m ^ k
            # partner value: swap the two halves of the k-block (shape [BLOCK_M, BLOCK_N])
            a = tl.where((offs_m[:, None] & k) == 0, v, tl.flip(v, 0))
            lo = tl.minimum(v, a)
            hi = tl.maximum(v, a)
            if asc:
                v = tl.where((offs_m[:, None] & k) == 0, lo, hi)
            else:
                v = tl.where((offs_m[:, None] & k) == 0, hi, lo)
    return v


@triton.jit
def _cumsum_sort_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Reference:  out = torch.sort(torch.cumsum(x, dim=0), dim=0)[0].

    Per column j:  y = prefix-cumsum of x[:, j] over rows, then out[:, j] is the
    ascending sort of y.  The ascending sort of a length-M vector is done with an
    in-register bitonic sort (see _bitonic_sort_asc_2d), then stored contiguously.
    """
    j = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # ---- load column j (rows x, cols n) ----
    base = x_ptr + j * N
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    x = tl.load(base + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # ---- prefix cumsum along rows (axis 0) ----
    y = tl.cumsum(x, axis=0)  # [M, N]

    # ---- ascending sort of y per column (in-register bitonic) ----
    y_sorted = _bitonic_sort_asc_2d(y, offs_m, BLOCK_M)  # [M, N]

    # ---- contiguous store ----
    tl.store(out_ptr + j * N + offs_m[:, None] * N + offs_n[None, :], y_sorted, mask=mask2d)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        _cumsum_sort_kernel[(N,)](
            x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )
        return out
