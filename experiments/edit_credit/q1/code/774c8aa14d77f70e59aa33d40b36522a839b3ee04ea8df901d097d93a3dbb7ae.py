import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr, N, diag_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # x is square N x N; diagonal element i is at row i, col i -> flat index i*N + i
    idx = offs * N + offs
    x_diag = tl.load(x_ptr + idx, mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask)
    res = tl.where(cond, x_diag, tl.full((BLOCK_SIZE,), diag_val, dtype=x_diag.dtype))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = condition.shape[0]
        out = torch.empty_like(condition, dtype=x.dtype)
        BLOCK_SIZE = 16
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](condition, x, out, N, float(self.diag_val), BLOCK_SIZE=BLOCK_SIZE)
        return out
