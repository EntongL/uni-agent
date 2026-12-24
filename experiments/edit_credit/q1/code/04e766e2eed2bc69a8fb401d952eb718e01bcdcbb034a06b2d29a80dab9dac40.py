import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    y = tl.load(Y + row * N + cols, mask=mask, other=float('-inf'))
    lx = x - tl.logsumexp(x, axis=0)
    ly = y - tl.logsumexp(y, axis=0)
    tl.store(Out + row * N + cols, (lx == ly).to(Out.dtype.element_ty), mask=mask)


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
        _logsoftmax_eq_kernel[(rows,)](x2, y2, out, n, BLOCK=1024)
        return out.reshape(shape)
