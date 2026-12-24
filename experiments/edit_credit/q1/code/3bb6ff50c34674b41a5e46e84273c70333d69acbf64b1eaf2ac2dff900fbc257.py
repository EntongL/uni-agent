import torch
import triton
import triton.language as tl


@triton.jit
def _maxavg_pool_kernel(x, out, N, C, H, W):
    # x: (N, C, H, W), H=W=32
    # max_pool2d kernel=2 stride=2 -> (N, C, 16, 16)
    # avg_pool2d kernel=2 stride=2 -> (N, C, 8, 8)
    # grid: (N, C, 64) where last axis encodes i*8+j for i,j in [0,8)
    n = tl.program_id(0)
    c = tl.program_id(1)
    idx = tl.program_id(2)  # 0..63
    i = idx // 8
    j = idx % 8

    base = x + (n * C + c) * H * W

    # block (0,0): rows [2*i, 2*i+2), cols [2*j, 2*j+2)
    b00 = tl.max(tl.max(
        tl.load(base + (2 * i) * W + (2 * j)),
        tl.load(base + (2 * i) * W + (2 * j + 1)),
        tl.load(base + (2 * i + 1) * W + (2 * j)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 1)),
    ), 0)

    # block (0,1): rows [2*i, 2*i+2), cols [2*j+2, 2*j+4)
    b01 = tl.max(tl.max(
        tl.load(base + (2 * i) * W + (2 * j + 2)),
        tl.load(base + (2 * i) * W + (2 * j + 3)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 1) * W + (2 * j + 3)),
    ), 0)

    # block (1,0): rows [2*i+2, 2*i+4), cols [2*j, 2*j+2)
    b10 = tl.max(tl.max(
        tl.load(base + (2 * i + 2) * W + (2 * j)),
        tl.load(base + (2 * i + 2) * W + (2 * j + 1)),
        tl.load(base + (2 * i + 3) * W + (2 * j)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 1)),
    ), 0)

    # block (1,1): rows [2*i+2, 2*i+4), cols [2*j+2, 2*j+4)
    b11 = tl.max(tl.max(
        tl.load(base + (2 * i + 2) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 2) * W + (2 * j + 3)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 2)),
        tl.load(base + (2 * i + 3) * W + (2 * j + 3)),
    ), 0)

    result = (b00 + b01 + b10 + b11) / 4.0

    out_idx = (n * C + c) * 64 + idx
    tl.store(out + out_idx, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 4, W // 4), device=x.device, dtype=x.dtype)
        grid = (N, C, (H // 4) * (W // 4))
        _maxavg_pool_kernel[grid](x, out, N, C, H, W)
        return out
