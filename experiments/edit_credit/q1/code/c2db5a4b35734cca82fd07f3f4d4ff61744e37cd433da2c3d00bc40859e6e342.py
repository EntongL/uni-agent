import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_bias_kernel(X, Bias, Out,
                          HW, F, N,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    row = offs // HW
    col = offs % HW
    acc = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for f in range(0, F):
        x = tl.load(X + (row * F + f) * HW + col, mask=mask, other=0.0)
        exp_x = tl.exp(x)
        exp_neg = tl.exp(-x)
        acc += (exp_x - exp_neg) / (exp_x + exp_neg)
    b = tl.load(Bias)
    out = acc + b
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch, in_features, height, width = x.shape
        out = torch.empty((batch, 1, height, width), dtype=x.dtype, device=x.device)
        HW = height * width
        N = batch * HW
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_sum_bias_kernel[grid](
            x, self.bias, out,
            HW, in_features, N,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
