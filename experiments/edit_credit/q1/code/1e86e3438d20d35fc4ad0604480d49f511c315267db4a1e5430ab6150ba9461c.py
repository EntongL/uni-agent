import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + base + offs, mask=mask, other=1.0)
    x = tl.ceil(x)
    # masked lanes contribute identity (1) to the product
    prod = tl.prod(x, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _ceil_prod_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
