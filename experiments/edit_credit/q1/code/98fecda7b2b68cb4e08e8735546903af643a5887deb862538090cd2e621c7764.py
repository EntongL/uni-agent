import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_abs_kernel(X, Out, num_rows, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    step = tl.num_programs(0)
    while row < num_rows:
        xptr = X + row * N
        optr = Out + row * N
        offs = tl.arange(0, BLOCK_N)
        mask = offs < N
        x = tl.load(xptr + offs, mask=mask, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        diff = (x - x_max).to(tl.float64)
        exp = tl.exp(diff)
        denom = tl.sum(exp, axis=0)
        log_val = (diff - tl.log(denom)).to(tl.float32)
        tl.store(optr + offs, tl.abs(log_val), mask=mask)
        row += step


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        orig_shape = x.shape
        N = orig_shape[1]
        num_rows = x.numel() // N
        x2d = x.reshape(num_rows, N)
        out2d = out.reshape(num_rows, N)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (256,)
        _logsoftmax_abs_kernel[grid](
            x2d, out2d, num_rows, N, BLOCK_N=BLOCK_N
        )
        return out
