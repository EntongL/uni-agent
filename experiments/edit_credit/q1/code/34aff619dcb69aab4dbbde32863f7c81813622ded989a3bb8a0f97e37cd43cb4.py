import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsumexp_add_kernel(X, P0, P1, Out, COLS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    x = tl.load(X + row * COLS + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    val = m + tl.log(s) + tl.load(P0) + tl.load(P1)
    tl.store(Out + row, val)


class ModelNew(nn.Module):
    def __init__(self, paramlist):
        super().__init__()
        self.paramlist = nn.ParameterList(paramlist)

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty(rows, device=x.device, dtype=torch.float32)
        BLOCK = triton.next_power_of_2(cols)
        _logsumexp_add_kernel[(rows,)](
            x, self.paramlist[0], self.paramlist[1], out, cols, BLOCK=BLOCK
        )
        return out
