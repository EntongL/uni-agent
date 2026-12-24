import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(X, Bias, Out,
                          H, W, HW, F,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    h = tl.arange(0, BLOCK_H)
    w = tl.arange(0, BLOCK_W)
    mask2d = (h[:, None] < H) & (w[None, :] < W)

    # pointer to element (pid, 0, h, w)
    base = X + pid * HW + h[:, None] * W + w[None, :]
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    for f in range(0, F):
        x = tl.load(base + f * HW, mask=mask2d, other=0.0)
        exp_x = tl.exp(x)
        exp_neg = tl.exp(-x)
        acc += (exp_x - exp_neg) / (exp_x + exp_neg)

    b = tl.load(Bias)
    out = acc + b
    out_base = Out + pid * HW + h[:, None] * W + w[None, :]
    tl.store(out_base, out, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        HW = height * width
        BLOCK_H = triton.next_power_of_2(height)
        BLOCK_W = triton.next_power_of_2(width)
        grid = (batch,)
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out,
            height, width, HW, in_features,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
