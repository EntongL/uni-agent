import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_isinf_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=X.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offs
        m = idx < N
        vals = tl.load(base + idx, mask=m, other=1.0)
        acc = tl.where(m, acc * vals, acc)
    prod = tl.sum(acc, axis=0)
    inf = tl.full((), float("inf"), dtype=prod.dtype)
    isinf = (prod == inf) | (prod == -inf)
    tl.store(Out + row, isinf)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.randn(tensor_shape)

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_isinf_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
