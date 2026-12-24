import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    # Each program handles one row of length N (width*height flattened over last dim)
    # Row index = program id
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=float('-inf'))
    y = tl.load(Y + base + offs, mask=mask, other=float('-inf'))
    # log_softmax along the row
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_logsumexp = tl.log(tl.sum(tl.exp(x - x_max), axis=0)) + x_max
    y_logsumexp = tl.log(tl.sum(tl.exp(y - y_max), axis=0)) + y_max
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
        # flatten to 2D: [batch, n]
        x2 = x.reshape(batch, n)
        y2 = y.reshape(batch, n)
        grid = (batch,)
        _logsoftmax_eq_kernel[grid](x2, y2, out.reshape(batch, n), n, BLOCK=n)
        return out
