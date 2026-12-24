import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    vals = tl.where(mask, vals, 1.0)
    prod = tl.exp(tl.sum(tl.log(vals), 0))
    tl.store(out_ptr + row, prod)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _ceil_prod_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
