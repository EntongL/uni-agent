import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # For each n in [0, N), sum over K to get the (M, N) matrix
    # We process all N columns; N is small (32) so we loop
    # First pass: compute the summed values and track max for softmax
    # We need the full row for softmax, so compute all N columns

    # Load and sum: for each n, sum x[m, n, :] over k
    # Store results in a (BLOCK_M, N) accumulator
    # Since N=32, use a loop over n with scalar-ish access
    # Better: load (BLOCK_M, BLOCK_K) for each n

    # We'll accumulate into a (BLOCK_M, N) tensor
    # Use a loop over n
    n_range = tl.arange(0, 32)  # N is 32

    # Load full (BLOCK_M, N, K) is too big. Instead loop over n in chunks.
    # Since N=32, do it in one go but as 2D: reshape x to (M, N*K)
    # x[m, n, k] is at offset m*N*K + n*K + k
    # For a fixed m, the row of length N*K starts at m*N*K

    # Approach: for each n (0..N-1), load (BLOCK_M, K) and sum over K
    # Accumulate into result[BLOCK_M, N]
    # We build result column by column

    # Use a 2D accumulator (BLOCK_M, 32)
    # Initialize to 0
    result = tl.zeros((BLOCK_M, 32), dtype=tl.float32)

    for n in range(0, N):
        offs_k = tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        ptrs = x_ptr + (offs_m * N + n) * K + offs_k
        mask = m_mask[:, None] & k_mask[None, :]
        v = tl.load(ptrs, mask=mask, other=0.0)
        s = tl.sum(v, axis=1)  # (BLOCK_M,)
        # Place into column n of result
        # result is (BLOCK_M, 32), we need to set column n
        # Use where with n_range
        col_mask = (n_range == n)[None, :]
        result = tl.where(col_mask, s[:, None], result)

    # Softmax over N (axis=1)
    row_max = tl.max(result, axis=1)
    exp = tl.exp(result - row_max[:, None])
    denom = tl.sum(exp, axis=1)
    softmax_result = exp / denom[:, None]

    # tril: keep where m >= n
    offs_n = tl.arange(0, 32)
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    final = tl.where(tril_mask, softmax_result, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, final, mask=m_mask[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        M, N, K = shape[0], shape[1], shape[2]
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
        BLOCK_M = 16
        BLOCK_K = 64
        grid = (triton.cdiv(M, BLOCK_M),)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        )
        return out
