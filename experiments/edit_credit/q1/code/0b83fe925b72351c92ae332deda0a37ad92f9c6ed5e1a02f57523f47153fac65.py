import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, C, H, W, BLOCK: tl.constexpr):
    # x: [batch, C, H, W]; dim=C is the reduction axis.
    # result[k, j] = sum_i max_c x[i, c, k, j]
    # grid: (batch * H, W)
    pid = tl.program_id(0)
    w = tl.program_id(1)
    i = pid // H
    k = pid % H
    # reduce over C
    maxv = tl.full([1], float('-inf'), dtype=tl.float32)
    for c in range(C):
        ptr = X + ((i * C + c) * H + k) * W + w
        v = tl.load(ptr)
        maxv = tl.maximum(maxv, v)
    tl.store(Out + k * W + w, maxv)


@triton.jit
def _colsum_kernel(X, Out, H, W, BLOCK: tl.constexpr):
    # X: [H, W]; Out: [W]; Out[w] = sum_k X[k, w]
    w = tl.program_id(0)
    s = tl.zeros([1], dtype=tl.float32)
    for k in range(0, H, BLOCK):
        offs = k + tl.arange(0, BLOCK)
        mask = offs < H
        v = tl.load(X + offs * W + w, mask=mask, other=float('-inf'))
        s += tl.sum(v)
    tl.store(Out + w, s)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        batch, C, H, W = x.shape
        maxed = torch.empty((batch * H, W), device=x.device, dtype=torch.float32)
        _max_einsum_kernel[(batch * H, W)](x, maxed, C, H, W, BLOCK=1)
        out = torch.empty((W,), device=x.device, dtype=torch.float32)
        _colsum_kernel[(W,)](maxed, out, H, W, BLOCK=32)
        return out
