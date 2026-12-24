import torch
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(X, COND, OUT, DIAG_VAL, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    diag = tl.load(X + offs * (N + 1), mask=mask)
    c = tl.load(COND + offs, mask=mask, other=0)
    res = tl.where(c, diag, DIAG_VAL)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_dim = diag_dim
        self.diag_val = float(diag_val)

    def forward(self, condition, x):
        dev = x.device
        N = int(condition.numel())
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty(N, dtype=x.dtype, device=dev)
        _diag_where_kernel[(1,)](x, condition, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
