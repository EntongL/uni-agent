import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_expm1_kernel(y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel

    y = tl.load(y_ptr + offs, mask=mask)

    # SiLU: y * sigmoid(y)
    silu = y * tl.sigmoid(y)

    # expm1: exp(silu) - 1
    result = tl.exp(silu) - 1.0

    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # Linear in PyTorch
        y = self.linear(x)
        M, N = y.shape
        numel = M * N
        out = torch.empty_like(y)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _silu_expm1_kernel[grid](y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
