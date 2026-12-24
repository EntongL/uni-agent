import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # each program handles one row of length N along dim 1
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + pid * N + offs, mask=mask, other=float('-inf'))
    y = tl.load(Y + pid * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_shift = x - x_max
    y_shift = y - y_max
    x_exp = tl.exp(x_shift)
    y_exp = tl.exp(y_shift)
    x_logsoft = x_shift - tl.log(tl.sum(x_exp, axis=0))
    y_logsoft = y_shift - tl.log(tl.sum(y_exp, axis=0))
    eq = x_logsoft == y_logsoft
    tl.store(Out + pid * N + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        batch, width, height = x.shape
        n_rows = batch * width
        N = height
        BLOCK = triton.next_power_of_2(N)
        _logsoftmax_eq_kernel[(n_rows,)](x, y, out, N, BLOCK=BLOCK)
        return out
