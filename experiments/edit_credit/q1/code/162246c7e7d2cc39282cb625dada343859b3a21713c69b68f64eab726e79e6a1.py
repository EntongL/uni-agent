import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        S2, S3,
                        BLOCK_S1: tl.constexpr,
                        BLOCK_S2: tl.constexpr, BLOCK_S3: tl.constexpr):
    pid_s0 = tl.program_id(0)
    pid_tile = tl.program_id(1)

    # 2D tiling over the (S2, S3) output plane for this dim-0 index.
    offs_s2 = tl.arange(0, BLOCK_S2)
    offs_s3 = tl.arange(0, BLOCK_S3)
    offs_s1 = tl.arange(0, BLOCK_S1)
    tile_cols = S3 // BLOCK_S3
    row = pid_tile // tile_cols
    col = pid_tile % tile_cols

    s2_base = row * BLOCK_S2
    s3_base = col * BLOCK_S3

    offs = offs_s2[:, None] * S3 + (s3_base + offs_s3[None, :])
    mask = (offs_s2 < S2)[:, None] & (offs_s3 < S3)[None, :]

    # Load the full (BLOCK_S1, BLOCK_S2, BLOCK_S3) tile for this dim-0 index.
    ptrs = x_ptr + (pid_s0 * BLOCK_S1 + offs_s1[:, None, None]) * S2 * S3 + offs[None, :, :]
    tile = tl.load(ptrs, mask=mask[None, :, :], other=float('-inf'))
    mx = tl.max(tile, axis=0)  # reduce over dim 1 -> [BLOCK_S2, BLOCK_S3]

    sig = 1.0 / (1.0 + tl.exp(-mx))

    out_offs = pid_s0 * S2 * S3 + s2_base + offs
    tl.store(out_ptr + out_offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        S0, S1, S2, S3 = x.shape
        x = x.contiguous()
        out = torch.empty((S0, 1, S2, S3), device=x.device, dtype=x.dtype)

        BLOCK_S1 = S1  # reduce the whole dim-1 range in one tile (power of two)
        BLOCK_S2 = 8
        BLOCK_S3 = 128
        while BLOCK_S3 > 1 and S3 % BLOCK_S3 != 0:
            BLOCK_S3 //= 2
        while BLOCK_S2 > 1 and S2 % BLOCK_S2 != 0:
            BLOCK_S2 //= 2

        num_tiles = (S2 // BLOCK_S2) * (S3 // BLOCK_S3)
        grid = (S0, num_tiles)
        _max_sigmoid_kernel[grid](x, out, S2, S3,
                                  BLOCK_S1=BLOCK_S1,
                                  BLOCK_S2=BLOCK_S2, BLOCK_S3=BLOCK_S3)
        return out
