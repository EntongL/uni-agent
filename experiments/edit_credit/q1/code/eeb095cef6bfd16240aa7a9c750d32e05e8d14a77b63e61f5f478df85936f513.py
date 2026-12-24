import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(x_ptr, cond_ptr, out_ptr, diag_val, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # diagonal element x[i, i] for row/col index i
    diag = tl.load(x_ptr + offs * (N + 1), mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask)
    result = tl.where(cond, diag, diag_val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = condition.shape[0]
        out = torch.empty_like(condition, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](x, condition, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
