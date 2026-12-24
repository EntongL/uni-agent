import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    x_ptr,
    cond_ptr,
    out_ptr,
    diag_val,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # diagonal element of x at (i, i) -> flat index i * N + i
    diag_ptrs = x_ptr + offs * N + offs
    diag = tl.load(diag_ptrs, mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask)
    res = tl.where(cond, diag, diag_val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = x.shape[0]
        out = torch.empty_like(x.diagonal())
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](x, condition, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
