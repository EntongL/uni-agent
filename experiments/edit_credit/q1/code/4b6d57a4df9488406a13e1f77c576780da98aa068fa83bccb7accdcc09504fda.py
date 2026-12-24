import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(
    x_ptr,          # input  [M, N]
    out_ptr,        # output [M, N * repeats]
    M,              # rows of input
    N,              # cols of input
    repeats,        # repeat factor
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    j = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    m_mask = m < M
    j_mask = j < N
    x_mask = m_mask[:, None] & j_mask[None, :]   # [BM, BN]

    # x_tile[i, j] = x[m[i], j[j]]
    x_tile = tl.load(x_ptr + m[:, None] * N + j[None, :], mask=x_mask, other=0.0)

    # broadcast x_tile across the repeat axis
    rep = tl.arange(0, 8)
    x_reps = tl.broadcast_to(x_tile[:, :, None], (BLOCK_M, BLOCK_N, 8))

    # linear index within output row for each (j, rep)
    lin = j[None, :, None] * repeats + rep[None, None, :]          # [1, BN, 8]
    # full 3D mask [BM, BN, 8]
    rep_mask = rep[None, None, :] < repeats                         # [1, 1, 8]
    lin_mask = x_mask[:, :, None] & rep_mask

    # inclusive prefix sum over the repeat axis (dim 2)
    prefix = tl.cumsum(x_reps, axis=2)

    # store into out[m, 2*j + rep]
    out_idx = m[:, :, None] * (N * repeats) + lin
    tl.store(out_ptr + out_idx, prefix, mask=lin_mask)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = tuple(input_shape)

    def forward(self, x):
        M, N = x.shape[0], x.shape[1]
        repeats = self.repeats
        out = torch.empty((M, N * repeats), dtype=x.dtype, device=x.device)

        BLOCK_M = 32
        BLOCK_N = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _repeat_interleave_cumsum_kernel[grid](
            x, out, M, N, repeats,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        # cumsum along dim 0 over the repeated tensor
        out = torch.cumsum(out, dim=0)
        return out
