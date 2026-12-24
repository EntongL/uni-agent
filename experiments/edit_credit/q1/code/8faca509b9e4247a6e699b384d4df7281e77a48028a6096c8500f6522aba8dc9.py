import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * BLOCK + cols)
    y = tl.load(Y + row * BLOCK + cols)
    tl.store(Out + row * BLOCK + cols, (x == y).to(Out.dtype.element_ty))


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
        _logsoftmax_eq_kernel[(rows,)](x2, y2, out, BLOCK=n)
        return out.reshape(shape)
