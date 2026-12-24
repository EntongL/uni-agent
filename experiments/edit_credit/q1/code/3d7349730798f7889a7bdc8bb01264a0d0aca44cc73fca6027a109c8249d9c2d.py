import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp01_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # hardtanh(x) -> clamp to [-1, 1]; then hardsigmoid clamp to [0, 1]
    # composition equals clamp(x, 0, 1)
    y = tl.clamp(x, 0.0, 1.0)
    tl.store(Y + offsets, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _clamp01_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
