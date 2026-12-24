import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(X, Bias, Out, IN_FEATURES, HEIGHT, WIDTH,
                      BLOCK: tl.constexpr):
    # grid: (batch * HEIGHT * WIDTH)
    hw = HEIGHT * WIDTH
    idx = tl.program_id(0)
    h = idx // WIDTH
    w = idx % WIDTH
    b = idx // hw
    # load the in_features slice for this (b, h, w): contiguous along dim=1
    base = X + (b * IN_FEATURES + h * WIDTH + w) * 1
    # elements are at X[b, i, h, w] = offset b*IN*HW + i*HW + h*W + w
    base = X + b * IN_FEATURES * hw + h * WIDTH + w
    total = tl.zeros((), dtype=X.dtype.element_ty)
    for i in range(0, IN_FEATURES):
        vals = tl.load(base + i * hw)
        total += tl.math.tanh(vals)
    bias_val = tl.load(Bias)
    tl.store(Out + idx, total + bias_val)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        grid = (x.shape[0] * self.height * self.width,)
        _tanh_sum_kernel[grid](
            x, self.bias, out,
            self.in_features, self.height, self.width,
            BLOCK=32,
        )
        return out
