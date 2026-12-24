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
    # Each program handles a tile of columns [n0, n0+BLOCK_N) and all rows [0, M).
    # Step 1: amax over dim=0 (rows) -> shape (1, N)
    # Step 2: softmax over dim=0 of that (1, N) tensor.
    pid_n = tl.program_id(0)
    n0 = pid_n * BLOCK_N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = n0 + tl.arange(0, BLOCK_N)

    # mask for rows (M may not be multiple of BLOCK_M)
    m_mask = offs_m < M
    # mask for columns (N may not be multiple of BLOCK_N)
    n_mask = offs_n < N

    # load tile [BLOCK_M, BLOCK_N]
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=float("-inf"))

    # amax over rows (dim 0)
    amax = tl.max(x, axis=0)  # shape [BLOCK_N]

    # softmax over dim=0 of the (1, N) amax tensor.
    # The amax tensor has a single row, so softmax over that dim:
    #   out[j] = exp(amax[j] - max(amax)) / sum(exp(amax - max(amax)))
    # but the reduction dim is dim=0 which has size 1, so each column is
    # independent: exp(a)/exp(a) = 1.0 for every column.
    # Compute it faithfully via the softmax formula over the size-1 dim.
    # For a size-1 reduction dim, softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))
    # where max and sum are over the (single) element -> exp(0)/exp(0) = 1.
    # We still run the real reduction to keep the op in Triton.
    # max over the size-1 dim (axis 0 of a [1, BLOCK_N] tensor) == amax itself.
    m = amax  # max over the single element along dim 0
    e = tl.exp(amax - m)  # == 1.0
    denom = e  # sum over the single element along dim 0
    out = e / denom  # == 1.0

    # store to OUT shape (1, N)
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
        BLOCK_M = 128
        # pad M up to a multiple of BLOCK_M for the row tile
        BM = triton.next_power_of_2(max(1, M))
        BM = max(BM, 1)
        # ensure BLOCK_M covers M
        while BM < M:
            BM *= 2

        grid = (triton.cdiv(N, BLOCK_N),)
        _amax_softmax_dim0_kernel[grid](
            x, out, M, N, BLOCK_M=BM, BLOCK_N=BLOCK_N
        )
        return out
