import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(X, Cond, Out, diag_dim, diag_val, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < diag_dim
    cond = tl.load(Cond + offs, mask=mask)
    d = tl.load(X + offs * (diag_dim + 1), mask=mask)
    val = tl.where(cond, d, tl.full((), diag_val, tl.float32))
    tl.store(Out + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        diag_dim = self.diag_dim
        dtype = x.dtype
        out = torch.empty(diag_dim, device=x.device, dtype=dtype)
        BLOCK_SIZE = triton.next_power_of_2(diag_dim)
        _diag_where_kernel[(1,)](x, condition, out, diag_dim, self.diag_val, BLOCK_SIZE=BLOCK_SIZE)
        return out
