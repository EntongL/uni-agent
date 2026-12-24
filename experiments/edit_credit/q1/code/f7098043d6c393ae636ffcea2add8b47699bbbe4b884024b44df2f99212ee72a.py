import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=0.0)
    x = tl.minimum(tl.maximum(x, 0.0), 1.0)
    x_max = tl.max(x, axis=0)
    # for masked-out lanes, set to -inf so exp -> 0
    x_shifted = tl.where(mask, x - x_max, float('-inf'))
    exp = tl.exp(x_shifted)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = x_shifted - tl.log(sum_exp)
    log_softmax = tl.where(mask, log_softmax, 0.0)
    tl.store(Out + row * N + cols, log_softmax, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.view(x.size(0), -1)
        n = x.size(1)
        out = torch.empty_like(x)
        BLOCK_N = 128
        _clamp_log_softmax_kernel[(x.size(0),)](x, out, n, BLOCK_N=BLOCK_N)
        return out
