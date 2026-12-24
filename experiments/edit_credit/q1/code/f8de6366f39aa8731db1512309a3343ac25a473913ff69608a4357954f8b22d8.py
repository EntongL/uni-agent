import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_flatten_kernel(Xp, Op, W, WCP,
                                 BC: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % WCP
    m = pid // WCP

    base = m * (N * N * W)
    w0 = c * BC
    offs = tl.arange(0, BC)

    vals = tl.zeros((N, BC), tl.float32)
    for k in tl.static_range(N):
        row = tl.load(Xp + base + k * W + w0 + offs)
        vals = tl.where(tl.arange(0, N)[:, None] == k, row[None, :], vals)

    rank = tl.zeros((N, BC), tl.int32)
    for k in tl.static_range(N):
        for j in tl.static_range(N):
            less = (vals[j, :] < vals[k, :]) & (k > j)
            eqb = (vals[j, :] == vals[k, :]) & (k > j)
            rank = rank + less.to(tl.int32) + eqb.to(tl.int32)

    out_offs = m * (N * W) + w0 + offs
    tl.store(Op + tl.arange(0, N)[:, None] * W + out_offs[None, :], rank)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, Wd = x.shape
        M = B * H
        BC = 128
        WCP = (Wd + BC - 1) // BC
        out = torch.empty((B * K * H * Wd), device=x.device, dtype=torch.int64)
        _argsort_dim1_flatten_kernel[(M * WCP,)](x, out, Wd, WCP,
                                                 BC=BC, N=K)
        return out
