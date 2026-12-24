import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, gelu_zero_ptr, gelu_one_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0)
        acc += tl.max(tl.abs(x))
    any_val = tl.minimum(acc > 0, 1.0)
    # Select precomputed GELU value based on any result
    gelu_zero = tl.load(gelu_zero_ptr)
    gelu_one = tl.load(gelu_one_ptr)
    result = tl.where(any_val == 1.0, gelu_one, gelu_zero)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        # Precompute the two possible GELU outputs on the same device
        # torch.any returns bool; bool + float bias -> float
        # GELU(0 + bias) and GELU(1 + bias)
        zero_val = torch.zeros(1, device=x.device, dtype=torch.float32)
        one_val = torch.ones(1, device=x.device, dtype=torch.float32)
        gelu_zero = F.gelu(zero_val + self.bias)
        gelu_one = F.gelu(one_val + self.bias)
        BLOCK = 1024
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](x, gelu_zero, gelu_one, out, self.in_features, BLOCK=BLOCK)
        return out
