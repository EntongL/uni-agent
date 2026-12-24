import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    n_cols, eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = x * x
    mean = tl.sum(x, axis=0) / n_cols
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    y = (x - mean) * rstd * w + b
    tl.store(out_ptr + row * n_cols + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        out = torch.empty_like(x)
        n_cols = self.in_features
        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _square_layernorm_kernel[(x.shape[0],)](
            x, self.weight, self.bias, out,
            n_cols, self.layer_norm_eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
