import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr, N, diag_val, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # diagonal element of x for row/col i is at offset i*N + i
    diag = tl.load(x_ptr + offs * N + offs, mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask)
    res = tl.where(cond, diag, tl.full((BLOCK_SIZE,), diag_val, x_ptr.dtype.element_ty))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        x = x.contiguous()
        condition = condition.contiguous()
        N = condition.shape[0]
        out = torch.empty((N,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _diag_where_kernel[(1,)](condition, x, out, N, self.diag_val, BLOCK_SIZE=BLOCK_SIZE)
        return out
