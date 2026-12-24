import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    cond_ptr,
    x_ptr,
    dv_ptr,
    out_ptr,
    N,
    x_stride0,
    x_stride1,
    BLK: tl.constexpr,
):
    base = tl.program_id(0) * BLK
    offs = base + tl.arange(0, BLK)
    mask = offs < N

    dv = tl.load(dv_ptr)
    c = tl.load(cond_ptr + offs, mask=mask, other=0)
    d = tl.load(x_ptr + offs * x_stride0 + offs * x_stride1, mask=mask, other=0.0)
    val = tl.where(c, d, dv)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        x = x.contiguous()
        d0 = x.shape[0]
        d1 = x.shape[1]
        N = min(d0, d1)
        out = torch.empty(N, dtype=x.dtype, device=x.device)

        dv = self.diag_val
        if torch.is_tensor(dv):
            dv_t = dv.to(dtype=x.dtype, device=x.device).reshape(1).contiguous()
        else:
            dv_t = torch.tensor([dv], dtype=x.dtype, device=x.device)

        BLK = 16
        grid = (triton.cdiv(N, BLK),)
        _diag_where_kernel[grid](
            condition, x, dv_t, out, N,
            x.stride(0), x.stride(1),
            BLK=BLK,
        )
        return out
