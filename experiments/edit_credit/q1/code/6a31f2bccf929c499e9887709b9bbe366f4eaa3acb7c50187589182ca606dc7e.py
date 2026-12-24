import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_kernel(X, Out, N, BLOCK_N: tl.constexpr, PARAM_SUM: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    result = m + tl.log(s) + PARAM_SUM
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        n_rows, n_cols = x.shape
        out = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(n_cols)
        param_sum = float(sum(p.item() for p in self.paramlist))
        _logsumexp_kernel[(n_rows,)](x, out, n_cols, BLOCK_N=BLOCK_N, PARAM_SUM=param_sum)
        return out
