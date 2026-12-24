import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_eq_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    # X, Y, Out are 2D: [M, N] where M = batch*width, N = height
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    y = tl.load(Y + row * N + offs, mask=mask, other=float('-inf'))
    # logsoftmax along N
    x_max = tl.max(x, axis=0)
    y_max = tl.max(y, axis=0)
    x_exp = tl.exp(x - x_max)
    y_exp = tl.exp(y - y_max)
    x_log = tl.log(x_exp / tl.sum(x_exp, axis=0))
    y_log = tl.log(y_exp / tl.sum(y_exp, axis=0))
    eq = (x_log == y_log)
    tl.store(Out + row * N + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        x2 = x.reshape(M, N)
        y2 = y.reshape(M, N)
        out2 = out.reshape(M, N)
        BLOCK = triton.next_power_of_2(N)
        grid = (M,)
        _logsoftmax_eq_kernel[grid](x2, y2, out2, N, BLOCK=BLOCK)
        return out
