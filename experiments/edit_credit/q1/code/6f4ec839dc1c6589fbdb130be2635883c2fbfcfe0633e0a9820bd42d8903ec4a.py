import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_gelu_bias_kernel(x_ptr, bias_ptr, out_ptr, H, W, C,
                           BLOCK_SIZE: tl.constexpr):
    # row enumerates B*C*H; derive (b, c, h) from linear row id
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    h = row % H
    bc = row // H
    c = bc % C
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
    b = tl.load(bias_ptr + c).to(tl.float32)
    out = (gelu + b).to(out_ptr.dtype.element_ty)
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
        bias = self.bias.reshape(-1).contiguous()
        grid = (B * C * H,)
        _triu_gelu_bias_kernel[grid](x, bias, out, H, W, C,
                                     BLOCK_SIZE=triton.next_power_of_2(W))
        return out
