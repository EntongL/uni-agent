import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log1p_glu_kernel(X, Out,
                      C, HW,
                      BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C

    # contiguous channel split: first half [0, C), second half [C, 2C)
    base = (b * (2 * C) + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    x1 = tl.load(X + base + offs, mask=mask)
    x2 = tl.load(X + base + C * HW + offs, mask=mask)

    l1 = tl.log(x1 + 1.0)
    l2 = tl.log(x2 + 1.0)

    out = l1 * tl.sigmoid(l2)

    tl.store(Out + pid * HW + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

    def forward(self, x):
        B, C2, H, W = x.shape
        C = C2 // 2
        out = torch.empty((B, C, H, W), device=x.device, dtype=x.dtype)

        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _log1p_glu_kernel[grid](x, out, C, HW, BLOCK_SIZE=BLOCK_SIZE)
        return out
