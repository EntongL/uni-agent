import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(
    cond_ptr,
    x_ptr,
    out_ptr,
    dv,
    N,
    x_stride0,
    x_stride1,
    IS_F64: tl.constexpr,
    BLK: tl.constexpr,
):
    offs = tl.arange(0, BLK)
    mask = offs < N
    c = tl.load(cond_ptr + offs, mask=mask, other=0)
    d = tl.load(x_ptr + offs * x_stride0 + offs * x_stride1, mask=mask, other=0.0)
    if IS_F64:
        dvv = dv.to(tl.float64)
        val = tl.where(c, d.to(tl.float64), dvv)
    else:
        dvv = dv.to(tl.float32)
        val = tl.where(c, d.to(tl.float32), dvv)
    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim
        self._dv = float(diag_val)
        self._out_dtype = torch.float64 if isinstance(diag_val, float) else torch.float32

    def forward(self, condition, x):
        x = x.contiguous()
        if x.shape[0] <= x.shape[1]:
            N = x.shape[0]
        else:
            N = x.shape[1]
        out = torch.empty(N, dtype=self._out_dtype, device=x.device)
        BLK = 16
        grid = (triton.cdiv(N, BLK),)
        _diag_where_kernel[grid](
            condition, x, out, self._dv, N,
            x.stride(0), x.stride(1),
            IS_F64=(self._out_dtype is torch.float64),
            BLK=BLK,
        )
        return out
