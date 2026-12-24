import torch
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, Diag, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(X + offs * (N + 1), mask=mask)
    tl.store(Diag + offs, vals, mask=mask)


@triton.jit
def _where_kernel(COND, DIAG, OUT, DIAG_VAL, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    c = tl.load(COND + offs, mask=mask, other=0)
    d = tl.load(DIAG + offs, mask=mask, other=0.0)
    res = tl.where(c, d, DIAG_VAL)
    tl.store(OUT + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, diag_dim, diag_val):
        super(ModelNew, self).__init__()
        self.diag_dim = diag_dim
        self.diag_val = float(diag_val)

    def forward(self, condition, x):
        dev = x.device
        N = int(condition.numel())
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        diag = torch.empty(N, dtype=x.dtype, device=dev)
        _diag_kernel[(1,)](x, diag, N, BLOCK_SIZE=BLOCK_SIZE)
        out = torch.empty(N, dtype=x.dtype, device=dev)
        _where_kernel[(1,)](condition, diag, out, self.diag_val, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
