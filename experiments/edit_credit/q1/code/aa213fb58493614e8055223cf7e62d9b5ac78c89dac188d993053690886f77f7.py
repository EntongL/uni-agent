import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_square_layernorm_kernel(x_ptr, w_ptr, b_ptr, out_ptr, eps, n_elements, block_size: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, block_size)
    mask = offs < n_elements
    x = tl.load(x_ptr + pid * n_elements + offs, mask=mask, other=0.0)
    sq = x * x
    mean = tl.sum(sq) / n_elements
    diff = sq - mean
    var = tl.sum(diff * diff) / n_elements
    w = tl.load(w_ptr + offs, mask=mask, other=1.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    out = diff * tl.rsqrt(var + eps) * w + b
    tl.store(out_ptr + pid * n_elements + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps
        self.weight = nn.Parameter(torch.ones(in_features))
        self.bias = nn.Parameter(torch.zeros(in_features))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = self.in_features
        block_size = 512
        grid = (x.shape[0],)
        _fused_square_layernorm_kernel[grid](x, self.weight, self.bias, out,
                                             self.layer_norm_eps, n_elements,
                                             block_size=block_size)
        return out
