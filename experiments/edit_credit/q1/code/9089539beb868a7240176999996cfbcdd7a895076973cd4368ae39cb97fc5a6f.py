import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # selu: alpha * tanh(lambda - x) for x <= 0, else x
    lam = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    tanh_arg = lam - y
    tanh_val = tl.math.tanh(tanh_arg)
    result = tl.where(y <= 0, alpha * tanh_val, y)
    tl.store(Out + row * N + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.shape[-1]
        grid = (x.numel() // n,)
        _softmax_selu_kernel[grid](x, out, n, BLOCK_N=128)
        return out
