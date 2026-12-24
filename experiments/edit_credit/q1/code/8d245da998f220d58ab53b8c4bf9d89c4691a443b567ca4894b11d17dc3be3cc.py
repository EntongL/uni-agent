import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, out,
                               N: tl.constexpr, ROWS: tl.constexpr):
    # out is (ROWS, N); row r = i*4 + j, col k = stack index
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, N)
    # gather the 10 input planes into a (ROWS, N) block
    v0 = tl.load(x0 + rows)
    v1 = tl.load(x1 + rows)
    v2 = tl.load(x2 + rows)
    v3 = tl.load(x3 + rows)
    v4 = tl.load(x4 + rows)
    v5 = tl.load(x5 + rows)
    v6 = tl.load(x6 + rows)
    v7 = tl.load(x7 + rows)
    v8 = tl.load(x8 + rows)
    v9 = tl.load(x9 + rows)
    vals = tl.where(cols[None, :] == 0, v0[:, None],
          tl.where(cols[None, :] == 1, v1[:, None],
          tl.where(cols[None, :] == 2, v2[:, None],
          tl.where(cols[None, :] == 3, v3[:, None],
          tl.where(cols[None, :] == 4, v4[:, None],
          tl.where(cols[None, :] == 5, v5[:, None],
          tl.where(cols[None, :] == 6, v6[:, None],
          tl.where(cols[None, :] == 7, v7[:, None],
          tl.where(cols[None, :] == 8, v8[:, None],
                                   v9[:, None])))))))))
    # log softmax along the stack dim (cols)
    m = tl.max(vals, axis=1)
    exp = tl.exp(vals - m[:, None])
    lse = tl.log(tl.sum(exp, axis=1))
    result = vals - m[:, None] - lse[:, None]
    tl.store(out + rows[:, None] * N + cols[None, :], result)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out = torch.empty((12, 10), device=x[0].device, dtype=torch.float32)
        grid = (1,)
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], out,
            N=10, ROWS=12,
        )
        return out.permute(1, 0, 2)
