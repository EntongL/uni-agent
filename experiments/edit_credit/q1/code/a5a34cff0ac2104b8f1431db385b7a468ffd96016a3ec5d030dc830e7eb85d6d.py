import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, OUT, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    ptrs = X + row * N + offs_n
    x = tl.load(ptrs, mask=mask, other=float('-inf'))
    xmax = tl.max(x, 0)
    se = tl.exp(x - xmax)
    ssum = tl.sum(se, 0)
    logsum = xmax + tl.log(ssum)
    ls = x - logsum
    prod = tl.prod(ls, 0)
    tl.store(OUT + row, prod)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        N = x.shape[1]
        out = torch.empty((batch,), device=x.device, dtype=x.dtype)
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_prod_kernel[(batch,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
