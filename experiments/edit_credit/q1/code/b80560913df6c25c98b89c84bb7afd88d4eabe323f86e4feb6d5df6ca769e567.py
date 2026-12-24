import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_sigmoid_bias_kernel(X, Bias, Out, N: tl.constexpr):
    pid = tl.program_id(0)
    row = pid
    cols = tl.arange(0, N)
    x = tl.load(X + row * N + cols)
    # softplus: log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))
    # sigmoid: 1 / (1 + exp(-sp))
    sig = tl.sigmoid(sp)
    bias = tl.load(Bias + cols)
    result = sig + bias
    tl.store(Out + row * N + cols, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_rows = x.shape[0]
        n_cols = x.shape[1]
        _softplus_sigmoid_bias_kernel[(n_rows,)](x, self.bias, out, N=n_cols)
        return out
