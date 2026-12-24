import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, D, Out,
                        HW,
                        BLOCK_SIZE: tl.constexpr):
    # One program handles one full contiguous HW channel-slice (x[b, c, :, :]).
    # D has shape (1, C, 1, 1); divisor element for channel c is D[c].
    pid = tl.program_id(0)
    c = pid // HW
    base = pid * HW
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < HW

    dv = tl.load(D + c)
    x = tl.load(X + offs, mask=mask)
    out = tl.sigmoid(x) / dv
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        # Operator-faithful learned divisor, matching the reference's nn.Parameter(torch.randn(divisor_shape)).
        self.divisor = nn.Parameter(torch.randn(divisor_shape))
        self.B, self.C, self.H, self.W = input_shape
        self.HW = self.H * self.W

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (B * C,)
        _sigmoid_div_kernel[grid](x, self.divisor, out, HW,
                                  BLOCK_SIZE=BLOCK_SIZE)
        return out
