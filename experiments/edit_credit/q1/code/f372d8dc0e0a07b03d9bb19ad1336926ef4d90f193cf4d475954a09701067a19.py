import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    # Each program handles one row of length N.
    # Two-pass: first compute logsumexp, then compute log_softmax and compare.
    row = tl.program_id(0)
    base = row * N

    # Pass 1: compute max and sumexp for x and y
    x_max = float('-inf')
    y_max = float('-inf')
    for off in range(0, N, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
        y = tl.load(Y + base + offs, mask=mask, other=float('-inf'))
        x_max = tl.maximum(x_max, tl.max(x, axis=0))
        y_max = tl.maximum(y_max, tl.max(y, axis=0))

    x_sumexp = tl.zeros((), dtype=tl.float32)
    y_sumexp = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
        y = tl.load(Y + base + offs, mask=mask, other=float('-inf'))
        x_sumexp += tl.sum(tl.exp(x - x_max), axis=0)
        y_sumexp += tl.sum(tl.exp(y - y_max), axis=0)

    x_logsumexp = tl.log(x_sumexp) + x_max
    y_logsumexp = tl.log(y_sumexp) + y_max

    # Pass 2: compute log_softmax and compare
    for off in range(0, N, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
        y = tl.load(Y + base + offs, mask=mask, other=float('-inf'))
        x_ls = x - x_logsumexp
        y_ls = y - y_logsumexp
        result = (x_ls == y_ls)
        tl.store(Out + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        n = width * height
        x2 = x.reshape(batch, n)
        y2 = y.reshape(batch, n)
        grid = (batch,)
        _logsoftmax_eq_kernel[grid](x2, y2, out.reshape(batch, n), n, BLOCK=1024)
        return out
