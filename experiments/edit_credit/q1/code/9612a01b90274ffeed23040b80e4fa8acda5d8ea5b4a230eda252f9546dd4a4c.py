import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_kernel(X, OUT, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    base = X + row * K
    x = tl.load(base + offs, mask=mask, other=1.0)
    xc = tl.ceil(x)
    prod = tl.prod(xc, axis=0)
    tl.store(OUT + row, prod)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, K = x.shape
        x = x.contiguous()
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_K = max(16, triton.next_power_of_2(K))
        _ceil_prod_kernel[(M,)](x, out, K, BLOCK_K=BLOCK_K)
        return out
