import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    x = tl.load(X + idx, mask=mask)
    y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
    tl.store(Y + idx, y, mask=mask)


@triton.jit
def _gelu_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    x = tl.load(X + idx, mask=mask)
    y = 0.5 * x * (1.0 + tl.erf(x / 1.4142135623730951))
    tl.store(Y + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.linear = nn.Linear(input_features, input_features)

    def forward(self, x):
        out = torch.addmm(self.linear.bias, x, self.linear.weight.t())
        n = out.numel()
        tanh_buf = torch.empty_like(out)
        grid = lambda numel: (triton.cdiv(numel, 1024),)
        _tanh_kernel[grid(n)](out, tanh_buf, n, BLOCK_SIZE=1024)
        gelu_buf = torch.empty_like(out)
        _gelu_kernel[grid(n)](tanh_buf, gelu_buf, n, BLOCK_SIZE=1024)
        return gelu_buf
