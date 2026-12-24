import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, t1_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    t1 = tl.load(t1_ptr + row * N + cols, mask=mask, other=0.0)
    v = tl.minimum(x, t1)
    tl.store(out_ptr + row * N + cols, v, mask=mask)


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    v = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    vmax = tl.max(v, axis=0)
    e = tl.exp(v - vmax)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape1, shape2):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(shape1))
        self.tensor2 = nn.Parameter(torch.randn(shape2))

    def forward(self, x):
        m = torch.empty_like(x)
        out = torch.empty_like(x)
        N = x.shape[-1]
        BLOCK_N = triton.next_power_of_2(N)
        _min_kernel[(x.shape[0],)](x, self.tensor1, m, N, BLOCK_N=BLOCK_N)
        _softmax_kernel[(x.shape[0],)](m, out, N, BLOCK_N=BLOCK_N)
        return out
