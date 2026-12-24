import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, out,
                               N: tl.constexpr, BLOCK: tl.constexpr):
    # each program handles one (i, j) element across the 10 stacked tensors
    pid = tl.program_id(0)
    j = pid % 4
    i = pid // 4
    # load the 10 values for this (i, j)
    vals = tl.zeros((N,), dtype=tl.float32)
    for k in tl.range(0, N):
        if k == 0:
            v = tl.load(x0 + i * 4 + j)
        elif k == 1:
            v = tl.load(x1 + i * 4 + j)
        elif k == 2:
            v = tl.load(x2 + i * 4 + j)
        elif k == 3:
            v = tl.load(x3 + i * 4 + j)
        elif k == 4:
            v = tl.load(x4 + i * 4 + j)
        elif k == 5:
            v = tl.load(x5 + i * 4 + j)
        elif k == 6:
            v = tl.load(x6 + i * 4 + j)
        elif k == 7:
            v = tl.load(x7 + i * 4 + j)
        elif k == 8:
            v = tl.load(x8 + i * 4 + j)
        else:
            v = tl.load(x9 + i * 4 + j)
        vals = tl.where(tl.arange(0, N) == k, v, vals)
    # log softmax along the stack dim (N)
    m = tl.max(vals, axis=0)
    exp = tl.exp(vals - m)
    lse = tl.log(tl.sum(exp, axis=0))
    result = vals - m - lse
    for k in tl.range(0, N):
        if k == 0:
            tl.store(out + (i * 4 + j) * N + 0, result)
        elif k == 1:
            tl.store(out + (i * 4 + j) * N + 1, result)
        elif k == 2:
            tl.store(out + (i * 4 + j) * N + 2, result)
        elif k == 3:
            tl.store(out + (i * 4 + j) * N + 3, result)
        elif k == 4:
            tl.store(out + (i * 4 + j) * N + 4, result)
        elif k == 5:
            tl.store(out + (i * 4 + j) * N + 5, result)
        elif k == 6:
            tl.store(out + (i * 4 + j) * N + 6, result)
        elif k == 7:
            tl.store(out + (i * 4 + j) * N + 7, result)
        elif k == 8:
            tl.store(out + (i * 4 + j) * N + 8, result)
        else:
            tl.store(out + (i * 4 + j) * N + 9, result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty((3, 10, 4), device=x[0].device, dtype=torch.float32)
        grid = (12,)
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], out,
            N=10, BLOCK=16,
        )
        return out
