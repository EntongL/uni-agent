import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr, clip_value,
    M, N, DIM,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m_tiles = tl.cdiv(M, BLOCK)
    num_n_tiles = tl.cdiv(N, BLOCK)
    total_tiles = num_m_tiles * num_n_tiles
    num_prog = tl.num_programs(0)
    tile_idx = pid
    while tile_idx < total_tiles:
        m_tile = tile_idx // num_n_tiles
        n_tile = tile_idx % num_n_tiles
        i_off = m_tile * BLOCK + tl.arange(0, BLOCK)
        j_off = n_tile * BLOCK + tl.arange(0, BLOCK)
        i_mask = i_off < M
        j_mask = j_off < N
        mask2d = i_mask[:, None] & j_mask[None, :]
        x_val = tl.load(x_ptr + i_off[:, None] * N + j_off[None, :],
                        mask=mask2d, other=0.0)
        x_val = tl.minimum(tl.maximum(x_val, -clip_value), clip_value)
        if DIM == 0:
            MN = M * N
            base = i_off[:, None] * N + j_off[None, :]
            tl.store(out_ptr + 0 * MN + base, x_val, mask=mask2d)
            tl.store(out_ptr + 1 * MN + base, x_val, mask=mask2d)
            tl.store(out_ptr + 2 * MN + base, x_val, mask=mask2d)
        elif DIM == 1:
            base = i_off[:, None] * (3 * N) + j_off[None, :]
            tl.store(out_ptr + base + 0 * N, x_val, mask=mask2d)
            tl.store(out_ptr + base + 1 * N, x_val, mask=mask2d)
            tl.store(out_ptr + base + 2 * N, x_val, mask=mask2d)
        else:
            base = (i_off[:, None] * N + j_off[None, :]) * 3
            tl.store(out_ptr + base + 0, x_val, mask=mask2d)
            tl.store(out_ptr + base + 1, x_val, mask=mask2d)
            tl.store(out_ptr + base + 2, x_val, mask=mask2d)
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
        if DIM == 0:
            out = torch.empty((3, M, N), dtype=x.dtype, device=x.device)
        elif DIM == 1:
            out = torch.empty((M, 3, N), dtype=x.dtype, device=x.device)
        else:
            out = torch.empty((M, N, 3), dtype=x.dtype, device=x.device)
        BLOCK = 16
        grid = (256,)
        _clip_stack_kernel[grid](
            x, out, self.clip_value, M, N, DIM,
            BLOCK=BLOCK,
        )
        return out
