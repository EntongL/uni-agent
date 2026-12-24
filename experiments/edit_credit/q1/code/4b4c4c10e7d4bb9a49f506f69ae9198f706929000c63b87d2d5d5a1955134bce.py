import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_remainder_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    divisor,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Each program handles one (n, c) plane's output tile.
    # Output spatial size is H/2 x W/2 (kernel=2, stride=2, padding=0).
    n = tl.program_id(0)
    c = tl.program_id(1)
    oh = tl.program_id(2)
    ow = tl.program_id(3)

    # Output tile indices
    oh_idx = oh * BLOCK_H + tl.arange(0, BLOCK_H)
    ow_idx = ow * BLOCK_W + tl.arange(0, BLOCK_W)

    oh_mask = oh_idx < (H // 2)
    ow_mask = ow_idx < (W // 2)
    mask2d = oh_mask[:, None] & ow_mask[None, :]

    # Input coordinates: 2x2 block per output element
    ih0 = oh_idx * 2
    iw0 = ow_idx * 2

    base = (n * C + c) * H * W

    # Load 2x2 blocks
    a00 = tl.load(x_ptr + base + (ih0 * W + iw0), mask=mask2d, other=float('-inf'))
    a01 = tl.load(x_ptr + base + (ih0 * W + iw0 + 1), mask=mask2d, other=float('-inf'))
    a10 = tl.load(x_ptr + base + ((ih0 + 1) * W + iw0), mask=mask2d, other=float('-inf'))
    a11 = tl.load(x_ptr + base + ((ih0 + 1) * W + iw0 + 1), mask=mask2d, other=float('-inf'))

    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))

    # torch.remainder: result has sign of divisor (positive here)
    r = m - tl.floor(m / divisor) * divisor

    out_base = (n * C + c) * (H // 2) * (W // 2)
    tl.store(out_ptr + out_base + (oh_idx * (W // 2) + ow_idx), r, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (N, C, (H // 2) // BLOCK_H, (W // 2) // BLOCK_W)

        _maxpool_remainder_kernel[grid](
            x, out, N, C, H, W,
            self.divisor,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
