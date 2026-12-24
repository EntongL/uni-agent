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
    # product via log-sum-exp: prod(x) = exp(sum(log(x)))
    # masked lanes contribute log(1)=0 so they do not affect the sum
    s = tl.sum(tl.log(x), axis=0)
    prod = tl.exp(s)
    # isinf: |prod| == +inf (covers +inf and -inf)
    inf = tl.full((), float("inf"), tl.float32)
    isinf = tl.abs(prod) == inf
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
