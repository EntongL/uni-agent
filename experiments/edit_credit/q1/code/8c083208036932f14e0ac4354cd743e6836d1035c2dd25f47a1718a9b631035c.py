import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sm_kernel(xp, op, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    row = tl.load(xp + pid * N + offs)
    v = row - tl.max(row, axis=0)
    e = tl.exp(v)
    tl.store(op + pid, tl.sum(e, axis=0) / N)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        op = torch.empty(N, device=x.device, dtype=x.dtype)
        _sm_kernel[(N,)](x, op, M=M, N=N)
        return op
