import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x, out, N, C, H, W):
    # x: (N, C, H, W), H=W=32
    # max_pool2d kernel=2 stride=2 -> (N, C, 16, 16)
    # avg_pool2d kernel=2 stride=2 -> (N, C, 8, 8)
    # Each output element (n, c, i, j) where i in [0,8), j in [0,8)
    # comes from a 4x4 region of x starting at (2*i, 2*j)
    # Step 1: max over 2x2 blocks -> 16x16
    # Step 2: avg over 2x2 blocks of the max result -> 8x8
    # Combined: for output(i,j), take max of four 2x2 blocks, then average them
    n = tl.program_id(0)
    c = tl.program_id(1)
    i = tl.program_id(2)  # 0..7
    j = tl.program_id(3)  # 0..7

    # The 4x4 region in x: rows [2*i, 2*i+4), cols [2*j, 2*j+4)
    # Split into four 2x2 blocks:
    #   block(0,0): rows [2*i, 2*i+2), cols [2*j, 2*j+2)
    #   block(0,1): rows [2*i, 2*i+2), cols [2*j+2, 2*j+4)
    #   block(1,0): rows [2*i+2, 2*i+4), cols [2*j, 2*j+2)
    #   block(1,1): rows [2*i+2, 2*i+4), cols [2*j+2, 2*j+4)
    # max_pool gives max of each 2x2 block, avg_pool averages the four maxima

    base = x + (n * C + c) * H * W

    # block (0,0)
    b00 = tl.max(tl.max(
        tl.load(base + (2 * i) * W + (2 * j)),
        tl.load(base + (2 * i) * W + (2 * j + 1)),
        tl.load(base + (2 * i + 1) * W + (2 * j)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 1)),
    ), 0)

    # block (0,1)
    b01 = tl.max(tl.max(
        tl.load(base + (2 * i) * W + (2 * j + 2)),
        tl.load(base + (2 * i) * W + (2 * j + 3)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 3)),
    ), 0)

    # block (1,0)
    b10 = tl.max(tl.max(
        tl.load(base + (2 * i + 2) * W + (2 * j)),
        tl.load(base + (2 * i + 2) * W + (2 * j + 1)),
        tl.load(base + (2 * i + 3) * W + (2 * j)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 1)),
    ), 0)

    # block (1,1)
    b11 = tl.max(tl.max(
        tl.load(base + (2 * i + 2) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 2) * W + (2 * j + 3)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 3)),
    ), 0)

    result = (b00 + b01 + b10 + b11) / 4.0

    out_idx = (n * C + c) * 8 * 8 + i * 8 + j
    tl.store(out + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 4, W // 4), device=x.device, dtype=x.dtype)
        grid = (N, C, H // 4, W // 4)
        _maxavg_pool_kernel[grid](x, out, N, C, H, W)
        return out
