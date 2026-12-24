import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    in_features, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * in_features
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < in_features
    x = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x) / in_features
    diff = x - mean
    var = tl.sum(diff * diff) / in_features
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0)
    b = tl.load(b_ptr + cols, mask=mask, other=0.0)
    y = diff * rstd * w + b
    tl.store(out_ptr + base + cols, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        BLOCK_SIZE = 512
        grid = (x.shape[0],)
        _square_layernorm_kernel[grid](
            x, self.weight, self.bias, out,
            self.in_features, self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
