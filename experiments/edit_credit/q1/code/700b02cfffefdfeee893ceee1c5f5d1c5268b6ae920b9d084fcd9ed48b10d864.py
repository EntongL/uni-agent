import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_selu_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    y = exp / denom
    # selu is piecewise: for y >= 0, selu(y) = scale * y
    # (softmax output is always in (0,1), so this branch is taken)
    scale = 1.0507009873554804934193349852946
    alpha = 1.6732632423543772848170429916717
    pos = scale * y
    neg = scale * alpha * tl.math.tanh(scale * (y + 1.0)) - scale * alpha
    z = tl.where(y >= 0.0, pos, neg)
    tl.store(Out + row * N + offs, z, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[-1]
        grid = (x.numel() // n,)
        _softmax_selu_kernel[grid](x, out, n, BLOCK=triton.next_power_of_2(n))
        return out
