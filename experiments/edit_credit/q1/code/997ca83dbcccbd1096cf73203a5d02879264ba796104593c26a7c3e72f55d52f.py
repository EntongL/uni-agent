import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tril_topk_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    K,
    M_BLOCK: tl.constexpr,
    N_BLOCK: tl.constexpr,
):
    # x: (M, N), tril(x, 0): zero strictly above the diagonal.
    # topk(x, k=K, dim=0): keep the K largest rows (values, in descending order).
    offs_m = tl.arange(0, M_BLOCK)
    offs_n = tl.arange(0, N_BLOCK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptr = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptr, mask=mask2d, other=float("-inf"))

    # tril: zero where row < col (strictly above diagonal).
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask & mask2d, x, 0.0)

    # vals[row, col] = value of x[row, col] if row is among the K largest rows
    # (in descending order of row value); -inf otherwise.  vals is a full
    # (M_BLOCK, N_BLOCK) tensor, so no small-K constexpr shapes appear.
    vals = tl.full((M_BLOCK, N_BLOCK), float("-inf"), dtype=tl.float32)

    # Row-wise top-k along dim 0 via iterative max-argmax.  After each pick we
    # zero the whole chosen row so its max's row becomes -inf and never ties
    # again.  Guard kk < K so only the K largest rows are recorded.
    for kk in tl.static_range(M_BLOCK):
        if kk < K:
            m = tl.max(x, axis=0)
            vals = tl.where(offs_m[:, None] == kk, m, vals)
            # Zero the entire row that holds the current max (the only real
            # element equal to m is in that row; padding rows are -inf).
            x = tl.where(x == m, float("-inf"), x)

    # Gather the first K rows of vals (== the K largest rows) into the output.
    out_ptr_ = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    out_mask = (offs_m[:, None] < K) & mask_n[None, :]
    tl.store(out_ptr_, vals, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, matrix_size, k):
        super().__init__()
        self.matrix_size = tuple(matrix_size)
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((self.k, N), device=x.device, dtype=x.dtype)
        M_BLOCK = triton.next_power_of_2(M)
        N_BLOCK = triton.next_power_of_2(N)
        _tril_topk_kernel[(1,)](
            x,
            out,
            M,
            N,
            self.k,
            M_BLOCK=M_BLOCK,
            N_BLOCK=N_BLOCK,
        )
        return out
