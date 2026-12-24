import torch
import triton
import triton.language as tl


@triton.jit
def _diag_fill_kernel(cond_ptr, x_ptr, dv_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cond = tl.load(cond_ptr + offs, mask=mask)
    dval = tl.load(x_ptr + offs * (offs + 1) // 2, mask=mask)
    dv = tl.load(dv_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.where(cond, dval, dv), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_dim = int(diag_dim)
        n = self.diag_dim
        self._dv_scalar = float(diag_val)
        self.dv = torch.full((n,), self._dv_scalar, dtype=torch.float32)

    def forward(self, condition, x):
        n = int(self.diag_dim)
        out = torch.empty(n, dtype=x.dtype, device=x.device)
        if n > 0:
            dv_dev = self.dv.to(x.device)
            BLOCK = triton.next_power_of_2(max(n, 1))
            grid = (triton.cdiv(n, BLOCK),)
            _diag_fill_kernel[grid](condition, x, dv_dev, out, n, BLOCK=BLOCK)
        return out
