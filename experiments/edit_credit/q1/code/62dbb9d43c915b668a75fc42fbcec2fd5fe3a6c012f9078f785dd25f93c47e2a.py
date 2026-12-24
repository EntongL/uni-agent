import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr, clip_value,
    M, N, DIM,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # out shape depends on DIM:
    #   DIM == 0 -> (3, M, N)
    #   DIM == 1 -> (M, 3, N)
    #   DIM == 2 -> (M, N, 3)
    # Each output element equals clip(x_src, -clip_value, clip_value)
    # where x_src is the corresponding (i, j) of the (M, N) input.

    pid = tl.program_id(0)

    # total number of (i, j) tiles
    num_m_tiles = tl.cdiv(M, BLOCK_M)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    total_tiles = num_m_tiles * num_n_tiles

    # loop over tiles in steps of num_programs
    num_prog = tl.num_programs(0)
    tile_idx = pid
    while tile_idx < total_tiles:
        m_tile = tile_idx // num_n_tiles
        n_tile = tile_idx % num_n_tiles

        i_off = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        j_off = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        i_mask = i_off < M
        j_mask = j_off < N
        mask2d = i_mask[:, None] & j_mask[None, :]

        x_val = tl.load(x_ptr + i_off[:, None] * N + j_off[None, :],
                        mask=mask2d, other=0.0)
        x_val = tl.minimum(tl.maximum(x_val, -clip_value), clip_value)

        if DIM == 0:
            # out[k, i, j] for k in 0..2 ; shape (3, M, N)
            MN = M * N
            base = i_off[:, None] * N + j_off[None, :]
            for k in tl.static_range(3):
                tl.store(out_ptr + k * MN + base, x_val, mask=mask2d)
        elif DIM == 1:
            # out[i, k, j] ; shape (M, 3, N)
            base = i_off[:, None] * (3 * N) + j_off[None, :]
            for k in tl.static_range(3):
                tl.store(out_ptr + base + k * N, x_val, mask=mask2d)
        else:
            # out[i, j, k] ; shape (M, N, 3)
            base = (i_off[:, None] * N + j_off[None, :]) * 3
            for k in tl.static_range(3):
                tl.store(out_ptr + base + k, x_val, mask=mask2d)

        tile_idx += num_prog


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        DIM = self.stack_dimension
        out = torch.empty(x.shape if DIM is None else
                          (3, M, N) if DIM == 0 else
                          (M, 3, N) if DIM == 1 else (M, N, 3),
                          dtype=x.dtype, device=x.device)
        BLOCK_M = 32
        BLOCK_N = 32
        grid = (256,)
        _clip_stack_kernel[grid](
            x, out, self.clip_value, M, N, DIM,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out
