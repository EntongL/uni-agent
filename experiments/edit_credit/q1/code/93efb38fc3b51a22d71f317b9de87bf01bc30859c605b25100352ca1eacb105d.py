import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, out_ptr, n_cols, gelu_zero, gelu_one, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        acc += tl.abs(x)
    any_val = tl.max(acc) > 0
    result = tl.where(any_val, gelu_one, gelu_zero)
    tl.store(out_ptr + row * 1 + tl.arange(0, 1), result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        zero_val = torch.zeros((), dtype=torch.float32)
        one_val = torch.ones((), dtype=torch.float32)
        gelu_zero = F.gelu(zero_val + self.bias.cpu()).item()
        gelu_one = F.gelu(one_val + self.bias.cpu()).item()
        BLOCK = 1024
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](x, out, self.in_features, gelu_zero, gelu_one, BLOCK=BLOCK)
        return out
