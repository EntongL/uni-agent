import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                              eps, N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + cols)
    # sigmoid
    s = tl.sigmoid(x)
    # layer norm
    mean = tl.sum(s) / N
    diff = s - mean
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + cols)
    b = tl.load(bias_ptr + cols)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * N + cols, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps
        self.normalized_shape = normalized_shape

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.normalized_shape[0]
        grid = (x.shape[0],)
        _sigmoid_layernorm_kernel[grid](
            x, self.weight, self.bias, out,
            self.eps, N=N,
        )
        return out
