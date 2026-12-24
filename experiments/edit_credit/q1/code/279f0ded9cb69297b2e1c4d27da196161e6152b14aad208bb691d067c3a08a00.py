import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_combine(a, b):
    return a * b


@triton.jit
def _prod_isinf_kernel(X, OUT,
                       M, N,
                       BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    acc_vec = tl.full((BLOCK_N,), 1.0, dtype=X.dtype.element_ty)
    for start in tl.range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        vals = tl.load(base + offs, mask=mask, other=1.0)
        acc_vec = acc_vec * vals
    # reduce the per-lane products into a single scalar product
    prod_val = tl.reduce(acc_vec, _mul_combine, 0)
    # isinf(p) without tl.isinf: only +/-inf satisfy (p*0.5 == p) among nonzero values
    is_inf = (prod_val * 0.5 == prod_val) & (prod_val != 0)
    tl.store(OUT + row, is_inf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.M = tensor_shape[0]
        self.N = tensor_shape[1]

    def forward(self, x):
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.bool)
        BLOCK_N = min(triton.next_power_of_2(N), 1024)
        _prod_isinf_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
