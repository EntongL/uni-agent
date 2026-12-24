import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_prod_kernel(X, Out, M, K, BLOCK: tl.constexpr):
    # X: [batch, M, K] contiguous; Out: [batch, 1, K]
    pid = tl.program_id(0)  # batch index
    k = tl.program_id(1)    # column index in [0, K)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(X + (pid * M + k) * K + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    has_zero = tl.min(x, axis=0) == 0.0
    safe = tl.where(x == 0.0, 1.0, x)
    log_sum = tl.sum(tl.log(safe), axis=0)
    prod = tl.exp(log_sum)
    prod = tl.where(has_zero, 0.0, prod)
    tl.store(Out + (pid * K + k), prod)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        batch, m, k = shape[0], shape[1], shape[2]
        out = torch.empty((batch, 1, k), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(m)
        _relu_prod_kernel[(batch, k)](x, out, m, k, BLOCK=BLOCK)
        return out
