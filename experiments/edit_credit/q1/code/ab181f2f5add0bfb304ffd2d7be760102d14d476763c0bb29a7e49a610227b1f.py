import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_sigmoid_kernel(x_ptr, out_ptr,
                        S0, S1, S2, S3,
                        NUM_TILES,
                        BLOCK_S2: tl.constexpr, BLOCK_S3: tl.constexpr):
    pid = tl.program_id(0)

    offs_s2 = tl.arange(0, BLOCK_S2)
    offs_s3 = tl.arange(0, BLOCK_S3)
    tile_cols = S3 // BLOCK_S3
    tile_rows = S2 // BLOCK_S2

    # Fixed grid of NUM_TILES programs; loop tiles with tl.num_programs(0).
    # Walk the full (S0, tile_rows, tile_cols) tile space.
    p = pid
    for _ in range(S0 * tile_rows * tile_cols // NUM_TILES):
        a = p // (tile_rows * tile_cols)
        rem = p % (tile_rows * tile_cols)
        row = rem // tile_cols
        col = rem % tile_cols
        p += NUM_TILES

        s2_base = row * BLOCK_S2
        s3_base = col * BLOCK_S3

        offs = offs_s2[:, None] * S3 + (s3_base + offs_s3[None, :])
        mask = (offs_s2 < S2)[:, None] & (offs_s3 < S3)[None, :]

        # Reduce over S1 (dim 1): per (s2, s3) keep the running max.
        mx = tl.full([BLOCK_S2, BLOCK_S3], float('-inf'), tl.float32)
        for b in range(S1):
            base = x_ptr + a * S1 * S2 * S3 + b * S2 * S3
            x = tl.load(base + offs, mask=mask, other=float('-inf'))
            mx = tl.maximum(mx, x)

        sig = 1.0 / (1.0 + tl.exp(-mx))

        out_offs = a * S2 * S3 + s2_base + offs_s2[:, None] * S3 + (s3_base + offs_s3[None, :])
        tl.store(out_ptr + out_offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        S0, S1, S2, S3 = x.shape
        x = x.contiguous()
        out = torch.empty((S0, 1, S2, S3), device=x.device, dtype=x.dtype)

        BLOCK_S2 = 8
        BLOCK_S3 = 128
        while BLOCK_S3 > 1 and S3 % BLOCK_S3 != 0:
            BLOCK_S3 //= 2
        while BLOCK_S2 > 1 and S2 % BLOCK_S2 != 0:
            BLOCK_S2 //= 2

        tile_cols = S3 // BLOCK_S3
        tile_rows = S2 // BLOCK_S2
        NUM_TILES = 256

        _max_sigmoid_kernel[(NUM_TILES,)](
            x, out, S0, S1, S2, S3, NUM_TILES,
            BLOCK_S2=BLOCK_S2, BLOCK_S3=BLOCK_S3)
        return out
