import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, out_ptr, H, W, bias_val,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    h = row % H
    mask = offs < W
    base = row * W
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    keep = (offs >= h) & mask
    x = tl.where(keep, x, 0.0)
    k = 0.7978845608028654
    # tanh(x) = 1 - 2 / (exp(2x) + 1)  (tl has no tanh)
    e = tl.exp(2.0 * (k * (x + 0.044715 * x * x * x)))
    t = 1.0 - 2.0 / (e + 1.0)
    gelu = 0.5 * x * (1.0 + t)
    out = (gelu + bias_val).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + base + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias_shape = bias_shape
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        bias_val = float(self.bias[0].item())
        grid = (B * C * H,)
        _triu_gelu_bias_kernel[grid](x, out, H, W, bias_val,
                                     BLOCK_SIZE=triton.next_power_of_2(W))
        return out
