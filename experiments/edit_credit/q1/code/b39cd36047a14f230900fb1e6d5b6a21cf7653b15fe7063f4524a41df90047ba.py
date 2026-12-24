import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, Out,
    C0, C1, C2, H, W,
    DIVISOR,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nchw = C0 * H * W
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < nchw

    c0 = offs // (H * W)
    hw = offs % (H * W)
    h = hw // W
    w = hw % W

    x = tl.load(X + offs, mask=mask, other=0.0)
    x = x / DIVISOR

    c1 = tl.where(c0 >= C0, c0 - C0, 0)
    t1 = tl.load(T1 + c1 * H * W + hw, mask=mask, other=0.0)

    c2 = tl.where(c1 >= C1, c1 - C1, 0)
    t2 = tl.load(T2 + c2 * H * W + hw, mask=mask, other=0.0)

    val = tl.where(c0 < C0, x, tl.where(c0 < C0 + C1, t1, t2))
    tl.store(Out + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cin, H, W = x.shape
        C0 = Cin
        C1 = self.channels - C0
        C2 = self.channels - C0 - C1
        out = torch.empty((B, self.channels, H, W), device=x.device, dtype=x.dtype)
        if self.channels * H * W > 0:
            total = self.channels * H * W
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _div_cat_kernel[grid](
                x, self.tensor1, self.tensor2, out,
                C0, C1, C2, H, W,
                self.divisor,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
