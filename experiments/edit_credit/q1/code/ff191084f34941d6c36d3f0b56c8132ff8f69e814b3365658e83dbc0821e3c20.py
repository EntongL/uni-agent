import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(x_ptr, cond_ptr, out_ptr, N, stride_x, dv_f, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    diag = tl.load(x_ptr + offs * stride_x, mask=mask)
    cond = tl.load(cond_ptr + offs, mask=mask)
    dv = tl.full((BLOCK_SIZE,), dv_f, dtype=diag.dtype)
    res = tl.where(cond, diag, dv)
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
        D = x.shape[-1]
        dtype = x.dtype
        out = torch.empty((N,), dtype=dtype, device=x.device)
        dv_f = float(self.diag_val)
        BLOCK_SIZE = 32
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _diag_where_kernel[grid](x, condition, out, N, D + 1, dv_f, BLOCK_SIZE=BLOCK_SIZE)
        return out
