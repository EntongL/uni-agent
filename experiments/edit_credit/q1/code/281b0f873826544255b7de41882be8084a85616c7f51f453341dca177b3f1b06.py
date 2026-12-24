import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(X, Out,
                         NROW, NCOL, D,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    xptr = X + pid * NCOL + offs
    x = tl.load(xptr, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)

    m = tl.max(x, axis=0)
    m = tl.where(m == float('-inf'), 0.0, m)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    res = (s / D).to(Out.dtype.element_ty)

    tl.store(Out + pid, res)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            NROW, NCOL = x.shape
            if self.dim == 1:
                D = NCOL
                out = torch.empty((NROW,), device=x.device, dtype=x.dtype)
                BLOCK_SIZE = triton.next_power_of_2(D)
                _softmax_mean_kernel[(NROW,)](x, out, NROW, NCOL, D,
                                              BLOCK_SIZE=BLOCK_SIZE)
                return out
            elif self.dim == 0:
                D = NROW
                out = torch.empty((NCOL,), device=x.device, dtype=x.dtype)
                BLOCK_SIZE = triton.next_power_of_2(D)
                _softmax_mean_kernel[(NCOL,)](x.t().contiguous(), out, NCOL, NROW, D,
                                              BLOCK_SIZE=BLOCK_SIZE)
                return out
            else:
                return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
        else:
            return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
