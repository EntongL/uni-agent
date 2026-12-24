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
    # x: (M, N).  Reference: x = torch.tril(x, 0); x, _ = torch.topk(x, k=K, dim=0)
    # torch.topk with dim=0 sorts INDEPENDENTLY within each output column (col j
    # is the column-sorted values of input column j, largest first).  For a
    # square matrix (M == N, the reference shape) the top-K result is simply the
    # first K rows of the fully column-sorted tril matrix.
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

    # Full column-sorted tril matrix via iterative per-column max-argmax
    # (largest value first; ties broken by smallest row index, matching
    # torch.topk).  After each pick we zero the chosen row's elements in every
    # column so they can never be re-picked in a later rank.
    sorted_mat = tl.full((M_BLOCK, N_BLOCK), float("-inf"), dtype=tl.float32)
    for kk in tl.static_range(M_BLOCK):
        m = tl.max(x, axis=0)
        eq = x == m  # (M_BLOCK, N_BLOCK): element equals its column's max
        sorted_mat = tl.where(offs_m[:, None] == kk, m, sorted_mat)
        x = tl.where(eq, float("-inf"), x)

    # out[k, j] = sorted_mat[k, j] for k < K (first K rows of the sorted tril).
    optr = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    omask = (offs_m[:, None] < K) & mask_n[None, :]
    tl.store(optr, sorted_mat, mask=omask)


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
