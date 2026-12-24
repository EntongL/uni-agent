import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardtanh_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # hardtanh: clamp(x, -1, 1)
    x = tl.maximum(tl.minimum(x, 1.0), -1.0)
    # hardsigmoid via nn.Hardtanh(min_val=0, max_val=1): clamp(x, 0, 1)
    x = tl.maximum(tl.minimum(x, 1.0), 0.0)
    tl.store(Y + offsets, x, mask=mask)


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
        total_blocks = triton.cdiv(n_elements, BLOCK_SIZE)
        _hardtanh_hardsigmoid_kernel[(total_blocks,)](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
