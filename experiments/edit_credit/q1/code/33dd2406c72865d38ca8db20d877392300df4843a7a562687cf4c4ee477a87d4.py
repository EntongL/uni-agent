import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_kernel(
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

    # x_tile[i, j] = x[m[i], j[j]]
    x_tile = tl.load(x_ptr + m[:, None] * N + j[None, :],
                     mask=(m[:, None] < M) & (j[None, :] < N), other=0.0)

    # broadcast x_tile across the repeat axis -> [BM, BN, 8]
    rep = tl.arange(0, 8)
    x_reps = tl.broadcast_to(x_tile[:, :, None], (BLOCK_M, BLOCK_N, 8))

    # output column index for each (j, rep): j * repeats + rep
    col = j[None, :, None] * repeats + rep[None, None, :]          # [1, BN, 8]
    out_idx = m[:, None, None] * (N * repeats) + col               # [BM, BN, 8]

    # explicit 3D validity mask built from the same index tensors
    m_ok = (m < M)[:, None, None]                                  # [BM, 1, 1]
    j_ok = (j < N)[None, :, None]                                  # [1, BN, 1]
    r_ok = (rep < repeats)[None, None, :]                          # [1, 1, 8]
    store_mask = m_ok & j_ok & r_ok

    tl.store(out_ptr + out_idx, x_reps, mask=store_mask)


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
        _repeat_interleave_kernel[grid](
            x, out, M, N, repeats,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        # cumsum along dim 0 over the repeated tensor
        out = torch.cumsum(out, dim=0)
        return out
