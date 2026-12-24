import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _fused_softmax_prelu(X_ptr, W_ptr, OUT_ptr,
                         M, N,
                         BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    x = tl.load(X_ptr + pid_m * N + cols, mask=mask, other=float('-inf'))

    x_max = tl.max(x, 0)
    x_exp = tl.exp(x - x_max)
    x_sum = tl.sum(x_exp, 0)
    x_softmax = x_exp / x_sum

    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    result = tl.where(x_softmax >= 0, x_softmax, w * x_softmax)

    tl.store(OUT_ptr + pid_m * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_classes, num_prelu_features):
        super().__init__()
        self.num_classes = num_classes
        self.num_prelu_features = num_prelu_features
        self.register_buffer('prelu_weight', torch.ones(num_prelu_features))

    def forward(self, x):
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        out = torch.empty_like(x)
        _fused_softmax_prelu[(M,)](x, self.prelu_weight, out, M, N, BLOCK_N=BLOCK_N)
        return out
