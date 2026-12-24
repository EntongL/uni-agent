import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_remainder_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    divisor,
    BLOCK: tl.constexpr,
):
    # Each program handles a 1D tile of the flattened output spatial dim for one (n, c).
    n = tl.program_id(0)
    c = tl.program_id(1)
    tile = tl.program_id(2)

    OH = H // 2
    OW = W // 2
    OUT_W = OW

    idx = tile * BLOCK + tl.arange(0, BLOCK)
    total = OH * OW
    mask = idx < total

    oh_idx = idx // OUT_W
    ow_idx = idx % OUT_W

    ih0 = oh_idx * 2
    iw0 = ow_idx * 2

    base = (n * C + c) * H * W

    a00 = tl.load(x_ptr + base + (ih0 * W + iw0), mask=mask, other=float('-inf'))
    a01 = tl.load(x_ptr + base + (ih0 * W + iw0 + 1), mask=mask, other=float('-inf'))
    a10 = tl.load(x_ptr + base + ((ih0 + 1) * W + iw0), mask=mask, other=float('-inf'))
    a11 = tl.load(x_ptr + base + ((ih0 + 1) * W + iw0 + 1), mask=mask, other=float('-inf'))

    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))

    r = m - tl.floor(m / divisor) * divisor

    out_base = (n * C + c) * OH * OW
    tl.store(out_ptr + out_base + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)

        BLOCK = 1024
        OH = H // 2
        OW = W // 2
        total = OH * OW
        tiles = (total + BLOCK - 1) // BLOCK

        grid = (N, C, tiles)

        _maxpool_remainder_kernel[grid](
            x, out, N, C, H, W,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
