import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                               feature_size, eps,
                               BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < feature_size
    x = tl.load(x_ptr + row * feature_size + cols, mask=mask, other=0.0)
    # sigmoid
    x = tl.sigmoid(x)
    # layer norm over the row
    mean = tl.sum(x) / feature_size
    diff = x - mean
    var = tl.sum(diff * diff) / feature_size
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    b = tl.load(bias_ptr + cols, mask=mask, other=0.0)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * feature_size + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps
        self.feature_size = normalized_shape[0]

    def forward(self, x):
        out = torch.empty_like(x)
        feature_size = self.feature_size
        BLOCK_SIZE = triton.next_power_of_2(feature_size)
        _sigmoid_layer_norm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            feature_size, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
