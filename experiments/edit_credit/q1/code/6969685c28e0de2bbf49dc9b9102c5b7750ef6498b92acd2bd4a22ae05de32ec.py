import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out,
                     D, H, W,
                     BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    hw = tl.program_id(1)

    h = hw // W
    w = hw % W
    offs_d = tl.arange(0, BLOCK_D)
    base = X + b * D * H * W + h * W + w
    x = tl.load(base + offs_d * H * W, mask=offs_d < D, other=0.0)
    s = tl.sum(tl.math.tanh(x))

    bias_val = tl.load(Bias)
    out = s + bias_val

    tl.store(Out + b * H * W + hw, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, D, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        grid = (B, H * W)
        _tanh_sum_kernel[grid](x, self.bias, out, D, H, W, BLOCK_D=BLOCK_D)
        return out
