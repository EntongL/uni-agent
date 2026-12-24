import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, D, Out,
                        B, C, HW,
                        BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * HW
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < HW

    c = pid // HW
    dv = tl.load(D + c)

    x = tl.load(X + offs, mask=mask)
    s = tl.sigmoid(x)
    out = s / dv
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.B, self.C, self.H, self.W = input_shape
        self.HW = self.H * self.W

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _sigmoid_div_kernel[grid](x, self.divisor, out, B, C, HW,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
