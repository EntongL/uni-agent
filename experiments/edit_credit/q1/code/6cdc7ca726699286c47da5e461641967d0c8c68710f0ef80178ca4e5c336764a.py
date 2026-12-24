import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                               eps, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    # sigmoid
    s = tl.sigmoid(x)
    # layer norm over the row
    mean = tl.sum(s) / N
    diff = s - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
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
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.normalized_shape[0]
        BLOCK = triton.next_power_of_2(N)
        _sigmoid_layer_norm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            self.eps, N, BLOCK=BLOCK,
        )
        return out
