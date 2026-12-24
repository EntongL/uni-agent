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
    HW = H * W
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = C0 * HW + C1 * HW + C2 * HW
    mask = offs < total

    c0 = offs // HW
    hw = offs % HW

    # region 0: divided input x
    x_idx = c0 * HW + hw
    x_val = tl.load(X + x_idx, mask=mask & (c0 < C0), other=0.0) / DIVISOR

    # region 1: tensor1 (broadcast over B,H,W)
    c1 = c0 - C0
    t1_idx = c1 * HW + hw
    t1_val = tl.load(T1 + t1_idx, mask=mask & (c0 >= C0) & (c0 < C0 + C1), other=0.0)

    # region 2: tensor2 (broadcast over B,H,W)
    c2 = c0 - C0 - C1
    t2_idx = c2 * HW + hw
    t2_val = tl.load(T2 + t2_idx, mask=mask & (c0 >= C0 + C1), other=0.0)

    val = tl.where(c0 < C0, x_val, tl.where(c0 < C0 + C1, t1_val, t2_val))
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
        total = self.channels * H * W
        if total > 0:
            BLOCK_SIZE = 1024
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _div_cat_kernel[grid](
                x, self.tensor1, self.tensor2, out,
                C0, C1, C2, H, W,
                self.divisor,
                BLOCK_SIZE=BLOCK_SIZE,
            )
        return out
