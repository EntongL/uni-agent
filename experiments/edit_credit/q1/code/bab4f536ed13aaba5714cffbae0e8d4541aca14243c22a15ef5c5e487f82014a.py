import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, diag_val_ptr, out_ptr, total_n):
    pid = tl.program_id(0)
    if pid >= total_n:
        return
    r = 0
    for i in range(0, pid + 1):
        cv = tl.load(cond_ptr + i)
        r += tl.where(cv == 1, 1, 0)
    dval = tl.load(x_ptr + (r * (r + 1)) // 2)
    dv = tl.load(diag_val_ptr)
    out = tl.where(dval > dv, dval, dv)
    tl.store(out_ptr + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_dim = int(diag_dim)
        self._dv_scalar = float(diag_val)
        self.dv = torch.tensor([self._dv_scalar], dtype=torch.float32)

    def forward(self, condition, x):
        cond_u8 = condition.to(torch.uint8)
        n_true = int(cond_u8.sum().item())
        out = torch.empty(n_true, dtype=x.dtype, device=x.device)
        if n_true > 0:
            dv_dev = self.dv.to(x.device)
            _diag_where_kernel[(n_true,)](cond_u8, x, dv_dev, out, n_true)
        return out
