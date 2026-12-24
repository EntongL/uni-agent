import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr, diag_val,
                       N, BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    x_val = tl.load(x_ptr + i * (N + 1))
    c = tl.load(cond_ptr + i)
    res = tl.where(c, x_val, diag_val)
    tl.store(out_ptr + i, res)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_dim = diag_dim
        self.diag_val = float(diag_val)

    def forward(self, condition, x):
        cond = condition.reshape(-1)
        N = x.shape[0]
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        _diag_where_kernel[(N,)](cond, x, out, self.diag_val, N, BLOCK_SIZE=1)
        return out
