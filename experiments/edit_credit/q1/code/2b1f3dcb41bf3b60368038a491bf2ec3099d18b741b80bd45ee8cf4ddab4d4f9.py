import torch
import triton
import triton.language as tl


@triton.jit
def _sum_softmax_tril_kernel(
    x_ptr, out_ptr,
    N, K,
    BLOCK_K: tl.constexpr,
):
    # Each program handles one (batch, i) row of the output matrix.
    # x has shape (M, N, K). We sum over dim=N (size N) to get (M, K).
    # Then softmax over the last dim (K), then tril.
    m = tl.program_id(0)
    i = tl.program_id(1)  # row index in the (K, K) output

    # Sum over the N dimension: accumulate x[m, :, i]
    acc = tl.zeros([BLOCK_K], dtype=x_ptr.dtype.element_ty)
    # Actually we need sum over N for fixed i, giving a scalar per (m, i).
    # x[m, n, i] for n in [0, N)
    n_offs = tl.arange(0, BLOCK_K)
    n_mask = n_offs < N
    vals = tl.load(x_ptr + (m * N + n_offs) * K + i, mask=n_mask, other=0.0)
    s = tl.sum(vals, axis=0)

    # Now compute softmax over K dim for row i of the (K,K) matrix.
    # We need the full row: sum over N for each column j in [0, K).
    # Reload: for each j, sum over n of x[m, n, j].
    j_offs = tl.arange(0, BLOCK_K)
    j_mask = j_offs < K
    # x[m, n, j] -> pointer offset (m * N + n) * K + j
    # We need a 2D load: [BLOCK_N, BLOCK_K]
    # Load the whole slice x[m, :, :] as [N, K]
    n2 = tl.arange(0, BLOCK_K)
    n2_mask = n2 < N
    tile = tl.load(
        x_ptr + (m * N + n2[:, None]) * K + j_offs[None, :],
        mask=n2_mask[:, None] & j_mask[None, :],
        other=0.0,
    )
    row_sum = tl.sum(tile, axis=0)  # [BLOCK_K] over j

    # softmax over j
    max_val = tl.max(row_sum, axis=0)
    exp = tl.exp(row_sum - max_val)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom

    # tril: keep j <= i
    result = tl.where(j_offs <= i, softmax, 0.0)
    tl.store(out_ptr + m * K * K + i * K + j_offs, result, mask=j_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, num_dims):
        super().__init__()
        self.num_dims = num_dims

    def forward(self, x):
        x = x.contiguous()
        M, N, K = x.shape
        out = torch.empty_like(x)
        BLOCK_K = max(N, K)
        # round up to power of 2 for tl.arange
        BLOCK_K = 1
        while BLOCK_K < max(N, K):
            BLOCK_K *= 2
        grid = (M, K)
        _sum_softmax_tril_kernel[grid](
            x, out, N, K, BLOCK_K=BLOCK_K,
        )
        return out
