import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_kernel(x_ptr, out_ptr, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * block_size + tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x * x, mask=mask)


@triton.jit
def _layernorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, n_elements, eps, block_size: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(x_ptr + pid * n_elements)
    w = tl.load(w_ptr)
    b = tl.load(b_ptr)
    mean = tl.sum(row) / n_elements
    diff = row - mean
    var = tl.sum(diff * diff) / n_elements
    out = diff * tl.rsqrt(var + eps) * w + b
    tl.store(out_ptr + pid * n_elements, out)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        sq = torch.empty_like(x)
        sq_block = _next_pow2(x.shape[-1])
        sq_grid = (x.shape[0],)
        _square_kernel[sq_grid](x, sq, x.shape[-1], block_size=sq_block)
        out = torch.empty_like(x)
        ln_block = _next_pow2(self.in_features)
        ln_grid = (x.shape[0],)
        _layernorm_kernel[ln_grid](sq, self.weight, self.bias, out, self.in_features,
                                   self.layer_norm_eps, block_size=ln_block)
        return out
