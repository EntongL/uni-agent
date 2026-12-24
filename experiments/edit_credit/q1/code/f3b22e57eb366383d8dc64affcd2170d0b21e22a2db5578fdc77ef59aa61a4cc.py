import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    # log-sum-exp denominator: log(sum(exp)) = logsumexp
    denom = tl.exp(tl.log(tl.sum(exp, axis=0)))
    softmax = exp / denom
    result = tl.cos(softmax)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK = triton.next_power_of_2(N)
        _softmax_cos_kernel[(1,)](x, out, N, BLOCK=BLOCK)
        return out
