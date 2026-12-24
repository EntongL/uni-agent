import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_dim0_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one column (n) of the (M, N) input.
    # amax over dim 0 -> scalar per column; softmax over dim 0 of a
    # size-1 (keepdim) slice -> 1.0.
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    # Column index for this program (BLOCK_N == 1 in practice).
    n0 = pid * BLOCK_N
    col = n0 + offs_n  # shape (BLOCK_N,)

    # Load the full column (M, BLOCK_N) and reduce over M.
    x_ptrs = x_ptr + offs_m[:, None] * N + col[None, :]
    mask_m = offs_m < M
    mask_n = col < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=float("-inf"))
    amax = tl.max(x, axis=0)  # shape (BLOCK_N,)

    # Softmax over dim 0 of the keepdim (size-1) slice:
    # exp(amax - amax) / sum(exp(amax - amax)) = 1 / 1 = 1.
    m = tl.max(amax, axis=0)  # scalar
    e = tl.exp(amax - m)      # shape (BLOCK_N,)
    denom = tl.sum(e, axis=0)  # scalar
    res = e / denom            # shape (BLOCK_N,)

    # Output shape (1, N): write row 0.
    out_ptrs = out_ptr + 0 * N + col
    tl.store(out_ptrs, res, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((1, N), device=x.device, dtype=x.dtype)
        BLOCK_M = triton.next_power_of_2(M)
        _amax_softmax_dim0_kernel[(N,)](
            x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=1
        )
        return out
