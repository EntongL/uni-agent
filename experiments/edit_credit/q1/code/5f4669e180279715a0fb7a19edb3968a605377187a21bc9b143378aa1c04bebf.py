import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    x_ptr, cond_ptr, out_ptr,
    N, D,
    diag_val,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # diag[i] = x[i, i]
    xdiag = tl.load(x_ptr + offs * (D + 1), mask=mask)
    c = tl.load(cond_ptr + offs, mask=mask)

    val = tl.where(c, xdiag, tl.full((BLOCK_SIZE,), diag_val, dtype=xdiag.dtype))
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = condition.shape[0]
        D = x.shape[1]
        out = torch.empty_like(x.diag())
        BLOCK_SIZE = 16
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](x, condition, out, N, D, self.diag_val,
                                 BLOCK_SIZE=BLOCK_SIZE)
        return out
