import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    X, OUT,
    B, C, H, W,          # input spatial sizes
    OH, OW,              # output spatial sizes (H + top + bottom, W + left + right)
    left, right, top, bottom,
    divisor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    n = B * C * OH * OW
    mask = idx < n

    w = idx % OW
    h = (idx // OW) % OH
    c = (idx // (OW * OH)) % C
    b = idx // (OW * OH * C)

    # source coordinate in input tensor
    si = w - left
    sj = h - top
    inside = (si >= 0) & (si < W) & (sj >= 0) & (sj < H)

    src = b * C * H * W + c * H * W + sj * W + si
    x = tl.load(X + src, mask=inside & mask, other=0.0)
    r = tl.math.round(x / divisor) * divisor
    tl.store(OUT + idx, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = tuple(pad_width)
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        left, right, top, bottom = self.pad_width
        divisor = float(self.rounding_divisor)
        B, C, H, W = x.shape
        OH = H + top + bottom
        OW = W + left + right
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        n = B * C * OH * OW
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _pad_round_kernel[grid](
            x, out, B, C, H, W, OH, OW,
            left, right, top, bottom, divisor,
            BLOCK=BLOCK,
        )
        return out
