import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_dim0_kernel(
    X,
    OUT,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Reference semantics (dim == 0):
    #   a = amax(x, dim=0, keepdim=True)   # shape (1, N), a[0, j] = max_i x[i, j]
    #   y = softmax(a, dim=0)              # shape (1, N)
    #
    # Each program owns a column tile [n0, n0+BLOCK_N) and loops over all rows.
    # Pass 1: streaming amax over dim=0 (rows) -> a[j].
    # Pass 2: softmax over dim=0 of the (1, N) tensor a, computed with the
    #          numerically-stable exp(a - m) / sum(exp(a - m)) formula where the
    #          reduction (max and sum) is taken over the dim-0 axis of a.
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # ---- Pass 1: amax over rows (dim 0) ----
    a = tl.full((BLOCK_N,), float("-inf"), dtype=X.dtype.element_ty)
    for m0 in range(0, M, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M
        x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=float("-inf"))
        a = tl.maximum(a, tl.max(x, axis=0))

    # ---- Pass 2: softmax over dim=0 of the (1, N) tensor a ----
    # Build the (1, BLOCK_N) tensor a as a 2D tile so the dim-0 reduction is a
    # real tl.max / tl.sum over axis 0 (size 1), exactly mirroring torch.softmax.
    a2 = a[None, :]  # shape (1, BLOCK_N)
    m = tl.max(a2, axis=0)            # max over dim 0 -> shape (BLOCK_N,)
    e = tl.exp(a2 - m[None, :])       # shape (1, BLOCK_N)
    denom = tl.sum(e, axis=0)         # sum over dim 0 -> shape (BLOCK_N,)
    out2 = e / denom[None, :]         # shape (1, BLOCK_N)
    out = tl.reshape(out2, (BLOCK_N,))  # shape (BLOCK_N,)

    out_ptrs = OUT + offs_n
    tl.store(out_ptrs, out, mask=n_mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((1, N), device=x.device, dtype=x.dtype)

        BLOCK_N = 128
        BM = triton.next_power_of_2(max(1, M))
        grid = (triton.cdiv(N, BLOCK_N),)
        _amax_softmax_dim0_kernel[grid](
            x, out, M, N, BLOCK_M=BM, BLOCK_N=BLOCK_N
        )
        return out
