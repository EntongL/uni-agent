import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(X, W, B, OUT, eps, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * N
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + cols, mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)
    y = xc * rstd * w + b
    out_ptr = OUT + row * N
    tl.store(out_ptr + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        N = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](x, self.weight, self.bias, out, self.eps, N,
                                       BLOCK_SIZE=BLOCK_SIZE)
        return out
