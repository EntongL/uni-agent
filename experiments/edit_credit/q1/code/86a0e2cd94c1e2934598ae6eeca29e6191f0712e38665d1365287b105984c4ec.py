import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, ROWS, N, BLOCK: tl.constexpr):
    num = tl.num_programs(0)
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    row = pid
    for i in range(ROWS // num):
        x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
        y = tl.load(Y + row * N + cols, mask=mask, other=float('-inf'))
        mx = tl.max(x, axis=0)
        lx = x - mx - tl.log(tl.sum(tl.exp(x - mx), axis=0))
        my = tl.max(y, axis=0)
        ly = y - my - tl.log(tl.sum(tl.exp(y - my), axis=0))
        tl.store(Out + row * N + cols, (lx == ly).to(Out.dtype.element_ty), mask=mask)
        row += num


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        n = shape[-1]
        rows = 1
        for d in shape[:-1]:
            rows *= d
        x2 = x.reshape(rows, n)
        y2 = y.reshape(rows, n)
        out = torch.empty(rows, n, dtype=torch.bool, device=x.device)
        _logsoftmax_eq_kernel[(256,)](x2, y2, out, rows, n, BLOCK=1024)
        return out.reshape(shape)
