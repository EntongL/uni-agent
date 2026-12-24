import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_silu_row_kernel(Xp, Op, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    ptr = Xp + row * N + offs_n
    x = tl.load(ptr, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    sm = e / s
    sig = 1.0 / (1.0 + tl.exp(-sm))
    out = sm * sig
    tl.store(Op + row * N + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        x2 = x.reshape(x.shape[0], x.shape[1])
        D0 = x2.shape[0]
        N = x2.shape[1]
        out = torch.empty_like(x2)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_silu_row_kernel[(D0,)](x2, out, N, BLOCK_N=BLOCK_N)
        return out.reshape(x.shape)
