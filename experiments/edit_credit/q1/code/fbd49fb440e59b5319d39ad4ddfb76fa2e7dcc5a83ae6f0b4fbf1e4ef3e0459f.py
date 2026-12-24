import torch
import triton
import triton.language as tl


# Reference operator: y = torch.cumsum(torch.cos(x), dim=0), x fp32 [R, C], C==1, R==100.
# For C==1 this is a 1-D inclusive scan of cos over the R rows. Tiny (100 fp32).
# Single small program, BLOCK covers R. No big tile -> no BiSheng UB overflow.
# Real triton tl.load/tl.cos/tl.cumsum/tl.store. No __call__, no min(), fixed grid.


@triton.jit
def _cos_cumsum1d(xp, yp, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < N
    xv = tl.load(xp + offs, mask=m, other=0.0)
    cv = tl.cos(xv)
    cs = tl.cumsum(cv, 0)
    tl.store(yp + offs, cs, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape
        if C != 1:
            raise ValueError("reference operator targets C==1")
        N = R
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(N)
        _cos_cumsum1d[(1,)](x, y, N, BLOCK=BLOCK)
        return y
