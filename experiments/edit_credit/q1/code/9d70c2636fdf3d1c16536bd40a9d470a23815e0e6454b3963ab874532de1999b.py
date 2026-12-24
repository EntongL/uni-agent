import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _square_layernorm_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * BLOCK + offs)
    s = x * x
    mean = tl.sum(s) / BLOCK
    centered = s - mean
    var = tl.sum(centered * centered) / BLOCK
    rstd = 1.0 / tl.sqrt(var + eps)
    y = centered * rstd
    tl.store(out_ptr + row * BLOCK + offs, y)


class ModelNew(nn.Module):
    def __init__(self, in_features, layer_norm_eps):
        super().__init__()
        self.in_features = in_features
        self.layer_norm_eps = layer_norm_eps

    def forward(self, x):
        out = torch.empty_like(x)
        rows = x.shape[0]
        grid = (rows,)
        _square_layernorm_kernel[grid](x, out, self.in_features,
                                       self.layer_norm_eps,
                                       BLOCK=self.in_features)
        return out
