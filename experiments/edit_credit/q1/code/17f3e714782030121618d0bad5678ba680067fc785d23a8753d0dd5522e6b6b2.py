import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    s = tl.sigmoid(x)
    # GELU (erf form)
    gelu = 0.5 * s * (1.0 + tl.math.erf(s * 0.7071067811865476))
    bias = tl.load(bias_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, gelu + bias, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _sigmoid_gelu_bias_kernel[grid](x, self.bias, out, n, BLOCK=BLOCK)
        return out
