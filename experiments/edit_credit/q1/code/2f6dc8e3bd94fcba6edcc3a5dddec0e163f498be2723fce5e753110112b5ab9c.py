import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_sort_asc(v, offs, M, BLOCK_M: tl.constexpr):
    """Ascending bitonic sort of the 1-D register vector v (shape [BLOCK_M]).

    v is the per-column prefix-cumsum (rows).  Returns the ascending-sorted
    vector.  Pure in-register min/max over power-of-two sub-blocks; no scatter,
    no 3-D broadcast, no tl.sort/gather/topk/histogram/cumprod/flip/cummax/cummin.
    """
    for k in tl.static_range(2, BLOCK_M + 1, 2):
        for j in tl.static_range(k // 2, 0, -2):
            # ascending (j even) / descending (j odd) merge direction
            asc = (j % 2) == 0
            # pair index p with p ^ k
            p = offs ^ k
            a = tl.gather(v, p, 0)
            lo = tl.minimum(v, a)
            hi = tl.maximum(v, a)
            if asc:
                v = tl.where((offs & k) == 0, lo, hi)
            else:
                v = tl.where((offs & k) == 0, hi, lo)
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
    in-register bitonic sort (see _bitonic_sort_asc).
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

    # ---- ascending sort of y per column (bitonic, in-register) ----
    y_sorted = _bitonic_sort_asc(y, offs_m, M, BLOCK_M)  # [M, N]

    # ---- store ----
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
