import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layernorm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr, eps, N):
    row = tl.program_id(0)
    cols = tl.arange(0, N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    s = tl.sigmoid(x)
    mean = tl.sum(s) / N
    diff = s - mean
    var = tl.sum(diff * diff) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=1.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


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
            x, self.weight, self.bias, out, self.eps, N,
            num_warps=4,
        )
        return out
