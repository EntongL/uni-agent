import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    m = tl.full([], float('-inf'), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + idx, mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.maximum(tl.max(xv), tl.max(yv)))
    exp_sum_x = tl.zeros([], dtype=tl.float32)
    exp_sum_y = tl.zeros([], dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + idx, mask=mask, other=float('-inf'))
        exp_sum_x += tl.sum(tl.exp(xv - m))
        exp_sum_y += tl.sum(tl.exp(yv - m))
    logsumexp_x = tl.log(exp_sum_x) + m
    logsumexp_y = tl.log(exp_sum_y) + m
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(X + base + idx, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + idx, mask=mask, other=float('-inf'))
        lx = xv - logsumexp_x
        ly = yv - logsumexp_y
        eq = tl.abs(lx - ly) < 1e-6
        tl.store(Out + base + idx, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        flat_x = x.reshape(-1)
        flat_y = y.reshape(-1)
        n = flat_x.numel()
        out = torch.empty(n, dtype=torch.bool, device=x.device)
        _logsoftmax_eq_kernel[(1,)](flat_x, flat_y, out, n, BLOCK=256)
        return out.reshape(x.shape)
