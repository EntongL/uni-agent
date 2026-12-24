import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_stable_sort_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per column j: y = cumsum over rows of x[:, j]; out[:, j] = ascending
    stable sort of y (ties broken by original row index).

    Stable ascending sort of a length-M vector is implemented by rank counting:
      rank[k] = #{m : y[m] < y[k]} + #{m < k : y[m] == y[k]}
    which is a permutation of 0..M-1, so out[rank[k]] = y[k] is a valid
    permutation store (no scatter aliasing).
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

    # ---- stable ascending sort of y per column ----
    yk = tl.where(mask_m[:, None], y, float("inf"))  # [M, N]
    yk_b = tl.expand_dims(yk, 1)  # [M, 1, N] -> [M, M, N]
    ym_b = tl.expand_dims(yk, 0)  # [1, M, N] -> [M, M, N]
    less = (ym_b < yk_b).to(tl.int32)
    eq = (ym_b == yk_b).to(tl.int32)
    lt_idx = (offs_m[None, :, None] < offs_m[:, None, None]).to(tl.int32)  # [M, M, 1]
    rank = tl.sum(less, axis=1) + tl.sum(eq * lt_idx, axis=1)  # [M, N]

    # ---- permutation store: out[rank[k], n] = y[k, n] ----
    # y3 broadcasts [M,1,N] -> [M,M,N]; addr3 = rank[:,None]*N + n broadcasts
    # [M,1,N] -> [M,M,N]; mask3 = (rank<M)[:,None] & mask_n broadcasts [M,1,N].
    y3 = tl.expand_dims(y, 1)
    addr3 = rank[:, None] * N + offs_n[None, :]
    mask3 = (rank < M)[:, None] & mask_n[None, :]
    tl.store(out_ptr + j * N + addr3, y3, mask=mask3)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(max(M, 1))
        BLOCK_N = triton.next_power_of_2(max(N, 1))
        _cumsum_stable_sort_kernel[(N,)](
            x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )
        return out
