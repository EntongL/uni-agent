import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(x_ptr, cond_ptr, out_ptr, diag_val,
                       diag_dim, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < diag_dim
    diag_vals = tl.load(x_ptr + offs * (diag_dim + 1), mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask, other=0)
    cond = cond.to(tl.int1)
    res = tl.where(cond, diag_vals, tl.full((), diag_val, dtype=x_ptr.dtype.element_ty))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        d = x.shape[0]
        out = torch.empty((d,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(d)
        _diag_where_kernel[(1,)](x, condition, out, self.diag_val, d, BLOCK_SIZE=BLOCK_SIZE)
        return out
