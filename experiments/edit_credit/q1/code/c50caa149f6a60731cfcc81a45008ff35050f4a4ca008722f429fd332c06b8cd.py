import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # x shape: [M, N, K]; sum over dim=2 (K) -> [M, N]
    # then softmax over last dim (N), then tril
    pid_m = tl.program_id(0)
    m = pid_m * BLOCK_M
    offs_m = m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_N)  # K == N == 64 in this problem

    m_mask = offs_m < M
    n_mask = offs_n < N

    # sum over K: load [BLOCK_M, BLOCK_N(K)] and sum along K
    # x is [M, N, K]; element (m, n, k) at x_ptr[(m * N + n) * K + k]
    # We need result[m, n] = sum_k x[m, n, k]
    # For fixed m, iterate over n (rows of the [N, K] slice)
    # Load the whole [N, K] block for this m and sum along K
    base = x_ptr + (offs_m * N) * N  # m * N * K, K == N
    # load [BLOCK_M, BLOCK_N(n), BLOCK_N(k)] -> too big for 3D; do 2D per m
    # Instead: for each m, load [N, K] and sum along K -> [N]
    # We'll process one m per program to keep it simple.
    m_idx = tl.program_id(0)
    if m_idx < M:
        # load [BLOCK_N(n), BLOCK_N(k)]
        ptrs = x_ptr + (m_idx * N * N) + offs_n[:, None] * N + offs_k[None, :]
        mask = (offs_n[:, None] < N) & (offs_k[None, :] < N)
        tile = tl.load(ptrs, mask=mask, other=0.0)
        row_sum = tl.sum(tile, axis=1)  # [BLOCK_N]
        # softmax over N
        row_max = tl.max(row_sum, axis=0)
        exp_vals = tl.exp(row_sum - row_max)
        denom = tl.sum(exp_vals, axis=0)
        softmax_vals = exp_vals / denom
        # tril: keep where n <= m
        tril_mask = offs_n <= m_idx
        result = tl.where(tril_mask, softmax_vals, 0.0)
        out_ptr + m_idx * N + offs_n
        tl.store(out_ptr + m_idx * N + offs_n, result, mask=offs_n < N)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N,
            BLOCK_M=1, BLOCK_N=N,
            num_warps=4,
        )
        return out
