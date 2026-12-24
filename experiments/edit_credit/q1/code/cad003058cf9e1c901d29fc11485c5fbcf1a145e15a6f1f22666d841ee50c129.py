import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(X, Bias, Out,
                           B, C, H, W,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // W
    col = pid % W
    keep = col >= row

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    ptrs = X + pid * W + offs

    x = tl.load(ptrs, mask=mask)
    x = tl.where(mask & keep, x, 0.0)

    # GELU exact: 0.5 * x * (1 + erf(x / sqrt(2)))
    r = x * 0.70710678118654752440
    g = 0.5 * x * (1.0 + tl.erf(r))

    bias = tl.load(Bias + pid)
    out = g + bias
    tl.store(Out + pid * W + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (B * C * H * W,)
        _triu_gelu_bias_kernel[grid](
            x, self.bias, out, B, C, H, W, BLOCK_SIZE=W
        )
        return out
