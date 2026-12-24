import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    condition_ptr,
    x_ptr,
    out_ptr,
    diag_val,
    n,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n

    cond = tl.load(condition_ptr + offs, mask=mask)
    # x is n x n row-major; diagonal element x[i, i] is at linear offset i*n + i
    d = tl.load(x_ptr + offs * (n + 1), mask=mask)
    res = tl.where(cond, d, tl.full((), diag_val, dtype=d.dtype))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        n = self.diag_dim
        x2d = x.reshape(n, n)
        out = torch.empty((n,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _diag_where_kernel[grid](
            condition, x2d, out, float(self.diag_val), n, BLOCK_SIZE=BLOCK_SIZE
        )
        return out
