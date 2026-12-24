import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_silu_2d_kernel(Xp, Op, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = Xp + row * N
    x = tl.load(base + offs_n, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    xmax = tl.where(xmax == float('-inf'), 0.0, xmax)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    sm = e / s
    sig = 1.0 / (1.0 + tl.exp(-sm))
    out = sm * sig
    tl.store(Op + row * N + offs_n, out, mask=mask)


@triton.jit
def _softmax_silu_general_kernel(Xp, Op, D0, D1, REST, N, BLOCK_N: tl.constexpr):
    i0 = tl.program_id(0)
    r = tl.program_id(1)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base_off = (i0 * D1) * REST + r
    x = tl.load(Xp + base_off + offs_n * REST, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    xmax = tl.where(xmax == float('-inf'), 0.0, xmax)
    e = tl.exp(x - xmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    sm = e / s
    sig = 1.0 / (1.0 + tl.exp(-sm))
    out = sm * sig
    tl.store(Op + base_off + offs_n * REST, out, mask=mask)


class ModelNew(nn.Module):
    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        out = torch.empty_like(x)
        if x.dim() == 1:
            N = shape[0]
            BLOCK_N = max(triton.next_power_of_2(N), 1)
            _softmax_silu_2d_kernel[(1,)](x, out, N, BLOCK_N=BLOCK_N)
            return out
        elif x.dim() == 2:
            D0, D1 = shape[0], shape[1]
            N = D1
            BLOCK_N = max(triton.next_power_of_2(N), 1)
            _softmax_silu_2d_kernel[(D0,)](x, out, N, BLOCK_N=BLOCK_N)
            return out
        else:
            D0 = shape[0]
            D1 = shape[1]
            REST = 1
            for i in range(2, x.dim()):
                REST *= shape[i]
            N = D1
            BLOCK_N = max(triton.next_power_of_2(N), 1)
            _softmax_silu_general_kernel[(D0, REST)](x, out, D0, D1, REST, N, BLOCK_N=BLOCK_N)
            return out
