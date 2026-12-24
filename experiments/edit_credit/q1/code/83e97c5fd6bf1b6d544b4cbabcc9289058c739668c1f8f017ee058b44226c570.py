import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(x_ptr, cond_ptr, out_ptr, diag_dim, x_stride0, diag_val):
    i = tl.program_id(0)
    x_val = tl.load(x_ptr + i * x_stride0 + i)
    cond = tl.load(cond_ptr + i)
    res = tl.where(cond, x_val, diag_val)
    tl.store(out_ptr + i, res)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        diag_dim = self.diag_dim
        out = torch.empty((diag_dim,), dtype=x.dtype, device=x.device)
        x_stride0 = x.stride(0) if x.stride(0) is not None else x.shape[1]
        _diag_where_kernel[(diag_dim,)](
            x, condition, out, diag_dim, x_stride0, self.diag_val
        )
        return out
