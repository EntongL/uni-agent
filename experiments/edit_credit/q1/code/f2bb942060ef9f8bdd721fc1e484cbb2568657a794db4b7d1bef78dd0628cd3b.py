import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    vals = tl.where(mask, vals, 1.0)
    logsum = tl.sum(tl.log(vals), 0)
    prod = tl.exp(logsum)
    tl.store(out_ptr + row, prod)


def _ceil_prod(x):
    x = x.contiguous()
    M, N = x.shape
    out = torch.empty((M,), dtype=x.dtype, device=x.device)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _ceil_prod_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _ceil_prod(x)
