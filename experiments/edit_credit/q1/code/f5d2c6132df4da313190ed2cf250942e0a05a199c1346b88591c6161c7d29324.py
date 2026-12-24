import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * K

    acc = 0.0
    offs = tl.arange(0, BLOCK_SIZE)
    for k in tl.range(0, K):
        v = tl.load(base + k)
        v = tl.maximum(v, 0.0)
        acc = acc + v
        tl.store(out_ptr + row * K + k, acc)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = x.contiguous()
        B, K = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _relu_cumsum_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
