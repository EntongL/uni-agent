import torch
import triton
import triton.language as tl


@triton.jit
def _max_avg_pool_kernel(x, out, N, C, H, W):
    # x: (N, C, H, W), H=W=32
    # max_pool2d kernel=2 stride=2 -> (N, C, 16, 16)
    # avg_pool2d kernel=2 stride=2 -> (N, C, 8, 8)
    # Each output element (n, c, i, j) where i in [0,8), j in [0,8)
    # comes from a 4x4 region of x starting at (2*i, 2*j)
    # Step 1: max over 2x2 blocks -> 16x16
    # Step 2: avg over 2x2 blocks of the max result -> 8x8
    # Combined: for each 4x4 region, compute max of four 2x2 maxima, then avg those four maxima
    n = tl.program_id(0)
    c = tl.program_id(1)
    i = tl.program_id(2)  # 0..7
    j = tl.program_id(3)  # 0..7

    # base index into x for this (n, c)
    base = (n * C + c) * H * W

    # The 4x4 region in x starts at row 2*i, col 2*j
    # We need max of four 2x2 sub-blocks, then average those four maxima
    # 2x2 block at (2*i + di, 2*j + dj) for di in {0,2}, dj in {0,2}

    # Load the 4x4 region
    rows = 2 * i + tl.arange(0, 4)
    cols = 2 * j + tl.arange(0, 4)
    region = tl.load(x + base + rows[:, None] * W + cols[None, :])

    # Reshape into four 2x2 blocks and compute max of each
    # Block (0,0): rows[0:2], cols[0:2]
    # Block (0,1): rows[0:2], cols[2:4]
    # Block (1,0): rows[2:4], cols[0:2]
    # Block (1,1): rows[2:4], cols[2:4]
    m00 = tl.max(region[0:2, 0:2])
    m01 = tl.max(region[0:2, 2:4])
    m10 = tl.max(region[2:4, 0:2])
    m11 = tl.max(region[2:4, 2:4])

    # Average the four maxima
    result = (m00 + m01 + m10 + m11) / 4.0

    # Store to output (N, C, 8, 8)
    out_idx = (n * C + c) * 8 * 8 + i * 8 + j
    tl.store(out + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, 8, 8), device=x.device, dtype=x.dtype)
        grid = (N, C, 8, 8)
        _max_avg_pool_kernel[grid](x, out, N, C, H, W)
        return out
