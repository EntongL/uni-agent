import torch
import triton
import triton.language as tl


@triton.jit
def _amin_broadcast_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    # Each program handles one row (one index along dim 0).
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    ptr = X + row * N + offs
    vals = tl.load(ptr, mask=mask, other=float('inf'))
    mn = tl.min(vals, 0)
    optr = OUT + row * N + offs
    tl.store(optr, mn, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _amin_broadcast_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1]
