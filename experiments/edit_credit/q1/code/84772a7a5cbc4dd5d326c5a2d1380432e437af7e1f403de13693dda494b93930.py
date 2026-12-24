import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=1.0)
    prod = tl.prod(x, axis=0)
    isinf = tl.isinf(prod)
    tl.store(OUT + row, isinf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor_shape = tensor_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_isinf_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
