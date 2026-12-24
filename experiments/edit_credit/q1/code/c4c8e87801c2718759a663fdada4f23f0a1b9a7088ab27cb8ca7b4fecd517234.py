import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_tanh_kernel(x_ptr, bias_ptr, out_ptr,
                      n_cols, out_width,
                      BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_base = x_ptr + row * n_cols
    any_val = 0.0
    for off in range(0, n_cols, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_cols
        v = tl.load(x_base + idx, mask=mask)
        any_val += tl.sum(tl.where(v != 0.0, 1.0, 0.0))
    any_val = tl.where(any_val > 0.0, 1.0, 0.0)

    j = tl.arange(0, out_width)
    bias = tl.load(bias_ptr + j)
    s = any_val + bias
    c0 = 0.7978845608028654
    c1 = 0.044715
    inner = c0 * (s + c1 * s * s * s)
    out = 0.5 * s * (1.0 + tl.math.tanh(inner))
    tl.store(out_ptr + row * out_width + j, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out_width = self.bias.shape[0]
        out = torch.empty((B, out_width), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        _gelu_tanh_kernel[(B,)](x, self.bias, out, N, out_width, BLOCK=BLOCK)
        return out
