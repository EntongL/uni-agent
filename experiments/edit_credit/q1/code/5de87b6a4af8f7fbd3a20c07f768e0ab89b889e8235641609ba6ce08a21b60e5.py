import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_sum_kernel(x_ptr, p0_ptr, p1_ptr, out_ptr, N,
                          BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    lse = m + tl.log(s)
    bsum = tl.load(p0_ptr) + tl.load(p1_ptr)
    tl.store(out_ptr + row, lse + bsum)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK_N = triton.next_power_of_2(cols)
        _logsumexp_sum_kernel[(rows,)](
            x, self.paramlist[0], self.paramlist[1], out, cols,
            BLOCK_N=BLOCK_N,
        )
        return out
