import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_sub_kernel(X1, X2, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(X1 + row * N + offs, mask=mask, other=0.0).to(tl.float64)
    b = tl.load(X2 + row * N + offs, mask=mask, other=0.0).to(tl.float64)
    diff = a - b

    neg = tl.where(mask & (diff < 0), 1, 0)
    negcnt = tl.sum(neg.to(tl.int32), axis=0)
    sign = tl.where((negcnt % 2) == 0, 1.0, -1.0)

    # log-sum-exp trick: product = sign * exp(sum(log|diff|)) in fp64
    logsum = tl.sum(tl.math.log(tl.abs(diff)), axis=0)
    acc = sign * tl.math.exp(logsum)
    tl.store(Out + row, acc.to(Out.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        M, N = x1.shape
        out = torch.empty((M,), dtype=x1.dtype, device=x1.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _prod_sub_kernel[(M,)](x1, x2, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
