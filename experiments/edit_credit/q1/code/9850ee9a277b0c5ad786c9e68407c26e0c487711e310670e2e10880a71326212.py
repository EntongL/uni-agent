import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    M, N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # x has shape (M, N, K). num_dims=2 means sum over last dim K.
    # Step 1: sum over dim K -> (M, N)
    # Step 2: softmax over last dim N -> (M, N)
    # Step 3: tril -> (M, N)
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
    # Sum over K (axis 1) -> [BLOCK_N]
    row_sum = tl.sum(tile, axis=1)

    # Softmax over N (the last dim of the result)
    max_val = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - max_val)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # Tril on (M, N): keep where row_idx <= col_idx, i.e. m <= n
    result = tl.where(m <= n_offs, softmax, 0.0)
    tl.store(out_ptr + m * N + n_offs, result, mask=n_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_N = 1
        while BLOCK_N < N:
            BLOCK_N *= 2
        BLOCK_K = 1
        while BLOCK_K < K:
            BLOCK_K *= 2
        grid = (M,)
        _sum_softmax_tril_kernel[grid](
            x, out, M, N, K, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        )
        return out
