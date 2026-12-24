import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * x, mask=mask)


@triton.jit
def _layer_norm_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr, n_elements,
                       eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * BLOCK + offs)
    mean = tl.sum(x) / BLOCK
    centered = x - mean
    var = tl.sum(centered * centered) / BLOCK
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(weight_ptr + offs)
    b = tl.load(bias_ptr + offs)
    y = centered * rstd * w + b
    tl.store(out_ptr + row * BLOCK + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = torch.ones(in_features)
        self.bias = torch.zeros(in_features)

    def forward(self, x):
        sq = torch.empty_like(x)
        n = x.numel()
        grid_sq = (triton.cdiv(n, 4096),)
        _square_kernel[grid_sq](x, sq, n, BLOCK=4096)
        out = torch.empty_like(x)
        rows = x.shape[0]
        grid_ln = (rows,)
        _layer_norm_kernel[grid_ln](sq, self.weight, self.bias, out,
                                    self.in_features, self.layer_norm_eps,
                                    BLOCK=self.in_features)
        return out
