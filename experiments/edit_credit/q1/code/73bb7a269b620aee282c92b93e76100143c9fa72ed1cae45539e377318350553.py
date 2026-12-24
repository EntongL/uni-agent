import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr, diag_val, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    diag = tl.load(x_ptr + offs * (N + 1), mask=mask)
    c = tl.load(cond_ptr + offs, mask=mask)
    res = tl.where(c, diag, diag_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = x.shape[0]
        out = torch.empty((N,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = max(16, triton.next_power_of_2(N))
        _diag_where_kernel[(1,)](
            condition, x, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
