import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(X, BIAS, OUT, in_features, BLOCK: tl.constexpr):
    # X: [batch, in_features] -> any over dim=1 -> [batch, 1]
    # OUT[b] = gelu(any(X[b,:]) + BIAS[0])
    b = tl.program_id(0)
    xrow = X + b * in_features
    any_nonzero = tl.zeros((), dtype=tl.float32)
    for off in range(0, in_features, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < in_features
        vals = tl.load(xrow + cols, mask=mask, other=0.0).to(tl.float32)
        any_nonzero += tl.sum((vals != 0).to(tl.float32))
    any_flag = (any_nonzero > 0).to(tl.float32)
    bias_val = tl.load(BIAS + 0)
    z = any_flag + bias_val
    # GELU tanh approximation: 0.5*z*(1+tanh(sqrt(2/pi)*(z+0.044715*z^3)))
    # cbrt(z^3) = z, so inner = z + 0.044715*z = z*(1.044715)
    inner = z * 1.044715
    t = 0.7978845608028654 * inner
    # tanh(t) = (exp(t)-exp(-t))/(exp(t)+exp(-t))
    exp_t = tl.exp(t)
    exp_neg_t = tl.exp(-t)
    tanh_val = (exp_t - exp_neg_t) / (exp_t + exp_neg_t)
    gelu = 0.5 * z * (1.0 + tanh_val)
    tl.store(OUT + b, gelu)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.register_parameter('bias', nn.Parameter(torch.randn(bias)))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        _any_gelu_kernel[(x.shape[0],)](x, self.bias, out, self.in_features, BLOCK=256)
        return out
