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
    # topk(x, k=K, dim=0): keep the K largest rows.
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

    # Partial top-k along dim 0 via iterative max-argmax (matches torch.topk:
    # largest value wins; ties broken by smallest row index).
    chosen = tl.zeros((K, M_BLOCK), dtype=tl.int32)
    vals = tl.full((K, M_BLOCK), float("-inf"), dtype=tl.float32)

    for kk in tl.static_range(K):
        m = tl.max(x, axis=0)
        best = tl.where(x == m, 1, 0)
        first = tl.min(tl.where(best > 0, offs_m, M_BLOCK), axis=0)
        # exclude rows already chosen in a previous iteration.
        already = tl.zeros((K, M_BLOCK), dtype=tl.int32)
        for j in tl.static_range(kk):
            already = already + tl.where(chosen[j] == offs_m, 1, 0)
        cand = tl.where(already == 0, first, M_BLOCK)
        pick = tl.min(cand)
        chosen = tl.where(kk == tl.arange(0, K)[:, None], pick, chosen)
        vals = tl.where(kk == tl.arange(0, K)[:, None], m, vals)
        # mask out the chosen row for the next iteration.
        x = tl.where(offs_m[None, :] == pick, float("-inf"), x)

    # Scatter the chosen rows into the output (K, N).
    optr = out_ptr + tl.arange(0, K)[:, None] * N + offs_n[None, :]
    omask = (tl.arange(0, K)[:, None] < K) & mask_n[None, :]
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
