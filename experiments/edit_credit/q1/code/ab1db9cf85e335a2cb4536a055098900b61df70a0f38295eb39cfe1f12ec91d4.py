import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    xv = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    yv = tl.load(Y + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(xv, axis=0)
    y_max = tl.max(yv, axis=0)
    x_exp = tl.exp(xv - x_max)
    y_exp = tl.exp(yv - y_max)
    x_lse = x_max + tl.log(tl.sum(x_exp, axis=0))
    y_lse = y_max + tl.log(tl.sum(y_exp, axis=0))
    x_ls = xv - x_lse
    y_ls = yv - y_lse
    res = (x_ls == y_ls)
    tl.store(Out + row * N + cols, res, mask=mask)


def _run(x, y):
    out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
    n_rows = x.shape[0] * x.shape[1]
    n_cols = x.shape[2]
    grid = (n_rows,)
    _logsoftmax_eq_kernel[grid](x, y, out, n_cols, BLOCK=256)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _run(x, y)
