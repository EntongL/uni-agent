import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(X, W, B, OUT, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)

    x = tl.load(X + row * BLOCK_SIZE + offs)
    x = tl.sigmoid(x)

    mean = tl.sum(x, axis=0) / BLOCK_SIZE
    x_centered = x - mean
    var = tl.sum(x_centered * x_centered, axis=0) / BLOCK_SIZE
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + offs)
    b = tl.load(B + offs)
    y = x_centered * rstd * w + b
    tl.store(OUT + row * BLOCK_SIZE + offs, y)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.numel() // x.shape[-1]
        feature = x.shape[-1]
        _sigmoid_layer_norm_kernel[(rows,)](
            x, self.weight, self.bias, out, self.eps, BLOCK_SIZE=feature
        )
        return out
