import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N, eps,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    s = tl.sigmoid(x)
    mean = tl.sum(s, 0) / N
    d = tl.where(mask, s - mean, 0.0)
    var = tl.sum(d * d, 0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    y = (s - mean) * rstd * w + b
    tl.store(out_ptr + row * N + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps
        self.N = normalized_shape[-1]

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.N
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _sigmoid_layer_norm_kernel[grid](x, self.weight, self.bias, out, N,
                                         self.eps, BLOCK_SIZE=BLOCK_SIZE)
        return out
