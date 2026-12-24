import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    condition_ptr,
    x_ptr,
    out_ptr,
    diag_val,
    N,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < N
    diag = tl.load(x_ptr + offs * (N + 1), mask=mask)
    cond = tl.load(condition_ptr + offs, mask=mask)
    res = tl.where(cond, diag, tl.full((), diag_val, dtype=diag.dtype))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        N = x.shape[0]
        out = torch.empty(N, device=x.device, dtype=x.dtype)
        BLK = 32
        grid = (triton.cdiv(N, BLK),)
        _diag_where_kernel[grid](
            condition,
            x,
            out,
            self.diag_val,
            N,
            BLK=BLK,
        )
        return out
