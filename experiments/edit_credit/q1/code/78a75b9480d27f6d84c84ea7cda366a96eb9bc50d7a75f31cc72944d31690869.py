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
    K_BLOCK: tl.constexpr,
):
    # x: (M, N), tril(x, 0): zero strictly above the diagonal.
    # topk(x, k=K, dim=0): keep the K largest rows (values, in descending order).
    offs_m = tl.arange(0, M_BLOCK)
    offs_n = tl.arange(0, N_BLOCK)
    offs_k = tl.arange(0, K_BLOCK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K
    mask2d = mask_m[:, None] & mask_n[None, :]

    ptr = x_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(ptr, mask=mask2d, other=float("-inf"))

    # tril: zero where row < col (strictly above diagonal).
    tril_mask = offs_m[:, None] >= offs_n[None, :]
    x = tl.where(tril_mask & mask2d, x, 0.0)

    # Row-wise top-k along dim 0 via iterative max-argmax.  After each pick we
    # zero the whole chosen row, so the max's row becomes -inf and never ties
    # again (avoids any need to track previously-chosen rows).
    vals = tl.full((K_BLOCK, M_BLOCK), float("-inf"), dtype=tl.float32)
    for kk in tl.static_range(K_BLOCK):
        if kk < K:
            m = tl.max(x, axis=0)
            vals = tl.where(offs_k[None, :] == kk, m, vals)
            # Zero the entire row that holds the current max (the only real
            # element equal to m is in that row; padding rows are -inf).
            x = tl.where(x == m, float("-inf"), x)

    # Scatter the chosen rows into the output (K, N).
    optr = out_ptr + offs_k[:, None] * N + offs_n[None, :]
    omask = mask_k[:, None] & mask_n[None, :]
    tl.store(optr, vals, mask=omask)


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
        K_BLOCK = triton.next_power_of_2(self.k)
        _tril_topk_kernel[(1,)](
            x,
            out,
            M,
            N,
            self.k,
            M_BLOCK=M_BLOCK,
            N_BLOCK=N_BLOCK,
            K_BLOCK=K_BLOCK,
        )
        return out
