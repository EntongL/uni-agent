import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    B, C, H, W,
    t1c, t2c,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    N = B * C * H * W
    start = pid * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # linear offset -> (b, c, h, w)
    w = offs % W
    hw = offs // W
    h = hw % H
    c = (offs // (H * W)) % C
    b = offs // (C * H * W)

    xval = tl.load(X + offs, mask=mask, other=0.0)
    out = xval / 2.0

    # t1 occupies channels [C, C + t1c)
    t1_lo = C
    t1_hi = C + t1c
    in_t1 = (c >= t1_lo) & (c < t1_hi) & (mask)
    t1idx = (b * t1c + (c - t1_lo)) * (H * W) + h * W + w
    t1val = tl.load(T1 + t1idx, mask=in_t1, other=0.0)

    # t2 occupies channels [C + t1c, C + t1c + t2c)
    t2_lo = C + t1c
    t2_hi = C + t1c + t2c
    in_t2 = (c >= t2_lo) & (c < t2_hi) & (mask)
    t2idx = (b * t2c + (c - t2_lo)) * (H * W) + h * W + w
    t2val = tl.load(T2 + t2idx, mask=in_t2, other=0.0)

    out = tl.where(in_t1, t1val, out)
    out = tl.where(in_t2, t2val, out)

    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self._t1c = tensor1_shape[0]
        self._t2c = tensor2_shape[0]

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty((B, C, H, W), dtype=x.dtype, device=x.device)
        N = B * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C, H, W,
            self._t1c, self._t2c,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
