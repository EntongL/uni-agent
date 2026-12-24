import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per column j: y = cumsum over rows of x[:, j], then ascending sort of y.

    The ascending sort of a length-M prefix-cumsum equals the ascending sort of
    the original column (the multiset of prefix sums is a bijection of the
    multiset of elements).  We therefore compute the prefix sums, then select
    the k-th smallest prefix sum for each rank k via a rank-counting pass.
    """
    j = tl.program_id(0)

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # ---- load column j (rows x, cols n) ----
    base = x_ptr + j * N
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]
    x = tl.load(base + offs_m[:, None] * N + offs_n[None, :], mask=mask2d, other=0.0)

    # ---- prefix cumsum along rows (axis 0) ----
    y = tl.cumsum(x, axis=0)

    # ---- ascending sort of y per column via rank counting ----
    # rank[k, n] = #{m : y[m, n] < y[k, n]}  (strict; ties -> stable order)
    yk = tl.where(mask_m[:, None], y, float("inf"))
    yk_b = tl.broadcast_to(yk, (BLOCK_M, BLOCK_M, BLOCK_N))
    ym_b = tl.broadcast_to(yk, (BLOCK_M, BLOCK_M, BLOCK_N))
    less = (ym_b < yk_b).to(tl.int32)
    rank = tl.sum(less, axis=1)  # [BLOCK_M(k), BLOCK_N]

    # ---- scatter: out[rank[k], n] = y[k, n] ----
    out_base = out_ptr + j * N
    out_mask = (rank < M)[:, None] & mask_n[None, :]
    tl.store(out_base + rank[:, None] * N + offs_n[None, :], y, mask=out_mask)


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
