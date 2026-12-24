import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, num_rows, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    if row >= num_rows:
        return
    xptr = X + row * N
    optr = Out + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(xptr + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    # x_max is finite because at least one element is loaded (N>0)
    exp = tl.exp(x - x_max)
    denom = tl.sum(exp, axis=0)
    log_val = (x - x_max) - tl.log(denom)
    tl.store(optr + offs, tl.abs(log_val), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        # LogSoftmax over dim=1. Reshape so dim=1 is contiguous last dim.
        orig_shape = x.shape
        N = orig_shape[1]
        num_rows = x.numel() // N
        x2d = x.reshape(num_rows, N)
        out2d = out.reshape(num_rows, N)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_abs_kernel[(num_rows,)](
            x2d, out2d, num_rows, N, BLOCK_N=BLOCK_N
        )
        return out
