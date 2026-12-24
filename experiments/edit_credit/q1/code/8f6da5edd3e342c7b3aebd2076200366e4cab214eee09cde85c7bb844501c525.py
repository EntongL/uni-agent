import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_layer_norm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                               n_features, eps,
                               BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_features
    x = tl.load(x_ptr + row * n_features + offs, mask=mask, other=0.0)
    # sigmoid
    x = tl.sigmoid(x)
    # layer norm over the full feature dim
    mean = tl.sum(x) / n_features
    diff = x - mean
    var = tl.sum(diff * diff) / n_features
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = diff * rstd * w + b
    tl.store(out_ptr + row * n_features + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(normalized_shape))
        self.bias = nn.Parameter(torch.randn(normalized_shape))
        self.eps = eps
        self.n_features = normalized_shape[0]

    def forward(self, x):
        out = torch.empty_like(x)
        n_features = self.n_features
        BLOCK = triton.next_power_of_2(n_features)
        _sigmoid_layer_norm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            n_features, self.eps,
            BLOCK=BLOCK,
        )
        return out
