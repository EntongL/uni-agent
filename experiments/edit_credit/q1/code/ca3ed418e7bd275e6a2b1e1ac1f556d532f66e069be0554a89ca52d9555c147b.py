import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_sum_kernel(X, P0, P1, Out, N_ROWS, N_COLS: tl.constexpr):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, N_COLS)
    x = tl.load(X + row * N_COLS + offs)
    m = tl.max(x)
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e))
    psum = tl.load(P0) + tl.load(P1)
    tl.store(Out + row, lse + psum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        p0 = self.paramlist[0].to(x.dtype)
        p1 = self.paramlist[1].to(x.dtype)
        grid = (n_rows,)
        _logsumexp_sum_kernel[grid](
            x, p0, p1, out, n_rows, N_COLS=n_cols
        )
        return out
