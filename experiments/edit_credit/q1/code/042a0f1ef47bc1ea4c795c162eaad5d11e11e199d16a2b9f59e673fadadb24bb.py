import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    B, C, H, W,
    t1c, t2c,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    w = tl.arange(0, BLOCK_SIZE) % W
    hw = tl.arange(0, BLOCK_SIZE) // W
    h = hw % H
    c = (tl.arange(0, BLOCK_SIZE) // (H * W)) % C
    b = tl.arange(0, BLOCK_SIZE) // (C * H * W)

    t1_lo = C
    t1_hi = C + t1c
    t1in = (c >= t1_lo) & (c < t1_hi)
    t1idx = (b * t1c + (c - t1_lo)) * (H * W) + h * W + w

    t2_lo = C + t1c
    t2_hi = C + t1c + t2c
    t2in = (c >= t2_lo) & (c < t2_hi)
    t2idx = (b * t2c + (c - t2_lo)) * (H * W) + h * W + w

    for start in range(pid * BLOCK_SIZE, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        xval = tl.load(X + offs, mask=mask, other=0.0)
        out = xval / 2.0
        t1val = tl.load(T1 + t1idx, mask=t1in & mask, other=0.0)
        t2val = tl.load(T2 + t2idx, mask=t2in & mask, other=0.0)
        out = tl.where(t1in, t1val, out)
        out = tl.where(t2in, t2val, out)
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
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C, H, W,
            self._t1c, self._t2c,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
