import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, dv_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = tl.load(cond_ptr + offs, mask=mask)
    diag = tl.load(x_ptr + offs * (N + 1), mask=mask)
    dv = tl.load(dv_ptr)
    res = tl.where(c, diag, dv.to(diag.dtype))
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = diag_val

    def forward(self, condition, x):
        N = self.diag_dim
        x = x.contiguous()
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        dv = torch.tensor(float(self.diag_val), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = max(triton.next_power_of_2(N), 1)
        _diag_where_kernel[(1,)](condition, x, dv, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
