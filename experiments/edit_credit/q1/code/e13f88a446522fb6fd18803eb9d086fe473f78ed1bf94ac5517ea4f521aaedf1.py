import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x has shape (M, N, K). num_dims = N (the middle dim, size 32).
    # Step 1: sum over dim N -> (M, K)
    # Step 2: softmax over last dim K -> (M, K)
    # Step 3: tril -> (M, K)
    m = tl.program_id(0)

    n_offs = tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    n_mask = n_offs < N
    k_mask = k_offs < K

    # Load x[m, :, :] as [BLOCK_N, BLOCK_K]
    tile = tl.load(
        x_ptr + (m * N + n_offs[:, None]) * K + k_offs[None, :],
        mask=n_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    # Sum over N (axis 0) -> [BLOCK_K]
    row_sum = tl.sum(tile, axis=0)

    # Softmax over K
    max_val = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - max_val)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # Tril: keep k <= m? No, tril on (M, K) matrix keeps row_idx <= col_idx.
    # row index is m, col index is k. Keep where m <= k.
    result = tl.where(m <= k_offs, softmax, 0.0)
    tl.store(out_ptr + m * K + k_offs, result, mask=k_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, K), dtype=x.dtype, device=x.device)
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2
        BLOCK_K = 1
        while BLOCK_K < K:
            BLOCK_K *= 2
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
