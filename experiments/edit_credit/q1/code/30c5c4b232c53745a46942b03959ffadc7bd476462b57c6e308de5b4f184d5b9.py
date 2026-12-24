import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_row_kernel(X, Out, NCOL, D, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = exp(x[i, j]) / (D * sum_j' exp(x[i, j']))
    #           = softmax(x, dim=1)[i, j] / D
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
    res = (e / (D * s)).to(Out.dtype.element_ty)

    tl.store(Out + pid * NCOL + offs, res, mask=mask)


@triton.jit
def _softmax_mean_col_kernel(X, Out, NROW, D, BLOCK_SIZE: tl.constexpr):
    # out[i, j] = softmax(x, dim=0)[i, j] / D
    pid = tl.program_id(0)  # column j
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < D

    x = tl.load(X + offs * NROW + pid, mask=mask, other=float('-inf'))
    x = x.to(tl.float32)

    m = tl.max(x, axis=0)
    m = tl.where(m == float('-inf'), 0.0, m)
    e = tl.exp(x - m)
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, axis=0)
    res = (e / (D * s)).to(Out.dtype.element_ty)

    tl.store(Out + offs * NROW + pid, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        if x.dim() == 2:
            NROW, NCOL = x.shape
            out = torch.empty_like(x)
            if self.dim == 1:
                D = NCOL
                BLOCK_SIZE = triton.next_power_of_2(D)
                _softmax_mean_row_kernel[(NROW,)](x, out, NCOL, D,
                                                  BLOCK_SIZE=BLOCK_SIZE)
            elif self.dim == 0:
                D = NROW
                BLOCK_SIZE = triton.next_power_of_2(D)
                _softmax_mean_col_kernel[(NCOL,)](x, out, NROW, D,
                                                  BLOCK_SIZE=BLOCK_SIZE)
            else:
                return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
            return out
        else:
            return torch.mean(torch.softmax(x, dim=self.dim), dim=self.dim)
