import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    # product across dim 1
    prod = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        vals = tl.load(base + cols, mask=mask, other=1.0)
        prod = prod * tl.prod(vals, axis=0)
    result = tl.isinf(prod)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.randn(tensor_shape)

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=torch.bool)
        N = x.shape[1]
        _prod_isinf_kernel[(x.shape[0],)](x, out, N, BLOCK_N=512)
        return out
