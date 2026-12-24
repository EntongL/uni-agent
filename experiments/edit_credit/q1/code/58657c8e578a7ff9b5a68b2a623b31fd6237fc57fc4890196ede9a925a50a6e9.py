import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_silu_bias_kernel(x_ptr, bias_ptr, out_ptr, in_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < in_features
    x = tl.load(x_ptr + row * in_features + offs, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    # SiLU: s * sigmoid(s)
    y = s * tl.sigmoid(s)
    b = tl.load(bias_ptr)
    tl.store(out_ptr + row, y + b)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (x.shape[0],)
        _sum_silu_bias_kernel[grid](
            x, self.bias, out, self.in_features, BLOCK=BLOCK,
        )
        return out
