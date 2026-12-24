import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_kernel(X, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    m = tl.full([], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(xv))
    exp_sum = tl.zeros([], dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        exp_sum += tl.sum(tl.exp(xv - m))
    logsumexp = tl.log(exp_sum) + m
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        tl.store(Out + base + idx, xv - logsumexp, mask=mask)


@triton.jit
def _eq_kernel(A, B, Out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    a = tl.load(A + pid * BLOCK + cols)
    b = tl.load(B + pid * BLOCK + cols)
    tl.store(Out + pid * BLOCK + cols, a == b)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        lx = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        ly = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _logsoftmax_kernel[(x.shape[0],)](x, lx, x.shape[1], BLOCK=x.shape[1])
        _logsoftmax_kernel[(x.shape[0],)](y, ly, x.shape[1], BLOCK=x.shape[1])
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _eq_kernel[(x.shape[0],)](lx, ly, out, BLOCK=x.shape[1])
        return out
