import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isnan_layernorm_kernel(x_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0)
    isnan = tl.math.isnan(x).to(tl.float32)
    mean = tl.sum(isnan) / N
    diff = isnan - mean
    var = tl.sum(diff * diff) / N
    rstd = tl.math.rsqrt(var + eps)
    y = diff * rstd
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = self.normalized_shape[-1]
        rows = x.numel() // N
        grid = (rows,)
        _isnan_layernorm_kernel[grid](x, out, N, self.eps, BLOCK=N)
        return out
