import torch
import triton
import triton.language as tl


@triton.jit
def _ceil_prod_row_kernel(x_ptr, out_ptr, K, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < K
    vals = tl.load(x_ptr + row * K + offs, mask=mask, other=1.0)
    vals = tl.ceil(vals)
    # product over the row computed via log-sum-exp so that masked (absent)
    # entries contribute log(1.0) = 0.0 and do not affect the product.
    logsum = tl.sum(tl.log(vals), axis=0)
    prod = tl.exp(logsum)
    # keepdim=True -> write into column 0 of every row
    tl.store(out_ptr + row, prod)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        if K == 0:
            # prod of an empty set along dim=1 -> 1.0, keepdim -> [M, 1]
            out.fill_(1.0)
            return out
        BLOCK_SIZE = _next_pow2(K)
        _ceil_prod_row_kernel[(M,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
