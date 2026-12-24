import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    base = x_ptr + row * N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    # numerically stable log-sum-exp, then log-softmax = x - lse
    # compute exp(x - lse) directly to minimize fp32 rounding
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e, axis=0))
    lsm = x - lse
    # exact GELU (erf): 0.5 * x * (1 + erf(x / sqrt(2)))
    y = 0.5 * lsm * (1.0 + tl.erf(lsm * 0.7071067811865476))
    tl.store(out_ptr + row * N + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
