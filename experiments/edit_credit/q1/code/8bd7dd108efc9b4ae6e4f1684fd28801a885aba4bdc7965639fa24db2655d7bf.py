import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_eq_kernel(X, Y, Out, HW, N, BLOCK_HW: tl.constexpr, BLOCK_N: tl.constexpr):
    n = tl.program_id(0)
    if n >= N:
        return
    base = n * HW
    x_max = tl.full([1], float('-inf'), dtype=tl.float32)
    y_max = tl.full([1], float('-inf'), dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        cols = off + tl.arange(0, BLOCK_HW)
        mask = cols < HW
        xv = tl.load(X + base + cols, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + cols, mask=mask, other=float('-inf'))
        x_max = tl.maximum(x_max, tl.max(xv, 0))
        y_max = tl.maximum(y_max, tl.max(yv, 0))
    x_sum = tl.full([1], 0.0, dtype=tl.float32)
    y_sum = tl.full([1], 0.0, dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        cols = off + tl.arange(0, BLOCK_HW)
        mask = cols < HW
        xv = tl.load(X + base + cols, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + cols, mask=mask, other=float('-inf'))
        x_sum += tl.sum(tl.exp(xv - x_max), 0)
        y_sum += tl.sum(tl.exp(yv - y_max), 0)
    x_logsumexp = x_max + tl.log(x_sum)
    y_logsumexp = y_max + tl.log(y_sum)
    for off in range(0, HW, BLOCK_HW):
        cols = off + tl.arange(0, BLOCK_HW)
        mask = cols < HW
        xv = tl.load(X + base + cols, mask=mask, other=float('-inf'))
        yv = tl.load(Y + base + cols, mask=mask, other=float('-inf'))
        x_ls = xv - x_logsumexp
        y_ls = yv - y_logsumexp
        eq = tl.abs(x_ls - y_ls) < 1e-6
        tl.store(Out + base + cols, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.shape[0]
        HW = x.shape[1] * x.shape[2]
        grid = (N,)
        _log_softmax_eq_kernel[grid](x, y, out, HW, N,
                                     BLOCK_HW=1024, BLOCK_N=1)
        return out
