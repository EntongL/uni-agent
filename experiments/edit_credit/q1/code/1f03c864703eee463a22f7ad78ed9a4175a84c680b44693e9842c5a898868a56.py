import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out,
                     D, H, W,
                     BLOCK: tl.constexpr):
    b = tl.program_id(0)
    hw = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK)
    offs_hw = tl.arange(0, BLOCK)

    x_ptrs = X + b * D * H * W + offs_d[:, None] * H * W + offs_hw[None, :]
    x = tl.load(x_ptrs, mask=(offs_d[:, None] < D) & (offs_hw[None, :] < H * W), other=0.0)
    x = tl.math.tanh(x)
    s = tl.sum(x, axis=0)

    bias_val = tl.load(Bias)
    out = s + bias_val

    out_ptrs = Out + b * H * W + offs_hw
    tl.store(out_ptrs, out, mask=offs_hw < H * W)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, D, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK = triton.next_power_of_2(max(D, H * W))
        grid = (B, triton.cdiv(H * W, BLOCK))
        _tanh_sum_kernel[grid](x, self.bias, out, D, H, W, BLOCK=BLOCK)
        return out
