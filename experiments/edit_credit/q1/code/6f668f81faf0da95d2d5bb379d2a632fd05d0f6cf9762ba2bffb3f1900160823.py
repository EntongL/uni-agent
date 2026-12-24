import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _any_gelu_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    any_val = tl.max(tl.abs(x), axis=0) > 0
    any_val = tl.where(any_val, 1.0, 0.0)
    b = tl.load(bias_ptr)
    result = any_val + b
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    result = 0.5 * result * (1.0 + tl.math.erf(result / tl.sqrt(2.0)))
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty((x.shape[0], 1), device=x.device, dtype=torch.float32)
        bias = torch.randn(1, device=x.device, dtype=torch.float32)
        BLOCK = 1024
        grid = (x.shape[0],)
        _any_gelu_kernel[grid](x, bias, out, self.in_features, BLOCK=BLOCK)
        return out
