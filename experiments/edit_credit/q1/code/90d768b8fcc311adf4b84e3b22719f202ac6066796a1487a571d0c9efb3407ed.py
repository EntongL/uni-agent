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
def _eq_kernel(A, B, Out, TOTAL, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for base in range(pid * BLOCK, TOTAL, nprog * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < TOTAL
        a = tl.load(A + idx, mask=mask, other=0.0)
        b = tl.load(B + idx, mask=mask, other=0.0)
        tl.store(Out + idx, a == b, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        lx = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        ly = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        _logsoftmax_kernel[(x.shape[0],)](x, lx, x.shape[1], BLOCK=x.shape[1])
        _logsoftmax_kernel[(x.shape[0],)](y, ly, x.shape[1], BLOCK=x.shape[1])
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        total = x.numel()
        _eq_kernel[(256,)](lx, ly, out, total, BLOCK=4096)
        return out
