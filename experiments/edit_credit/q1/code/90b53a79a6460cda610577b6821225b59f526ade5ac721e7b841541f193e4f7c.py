import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_sum_kernel(X, Params, Out, N_ROWS, N_PARAMS, N_COLS: tl.constexpr):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    offs = tl.arange(0, N_COLS)
    x = tl.load(X + row * N_COLS + offs)
    m = tl.max(x)
    e = tl.exp(x - m)
    lse = m + tl.log(tl.sum(e))
    psum = tl.zeros([1], dtype=tl.float32)
    for i in range(N_PARAMS):
        psum += tl.load(Params + i)
    tl.store(Out + row, lse + psum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty((n_rows,), dtype=x.dtype, device=x.device)
        n_params = len(self.paramlist)
        params = torch.cat([p.reshape(1) for p in self.paramlist]).to(x.dtype)
        grid = (n_rows,)
        _logsumexp_sum_kernel[grid](
            x, params, out, n_rows, n_params, N_COLS=n_cols
        )
        return out
