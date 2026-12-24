import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Y, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    x = tl.load(X + row * K + offs, mask=mask)
    x = tl.clamp(x, 0.0, 1.0)
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, 0)
    log_softmax = (x - x_max) - tl.log(e_sum)
    tl.store(Y + row * K + offs, log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        x = self.linear(x)
        B, K = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(K)
        _clamp_log_softmax_kernel[(B,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
