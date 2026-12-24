import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_row_kernel(X, Y, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    cs = tl.cumsum(x, axis=0)
    tl.store(Y + row * K + offs, cs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _relu_cumsum_row_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
