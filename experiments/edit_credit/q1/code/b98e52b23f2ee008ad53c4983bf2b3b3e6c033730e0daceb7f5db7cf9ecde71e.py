import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_prod_kernel(X, Out, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask)
    # nan-free where masked: set masked to -inf for max, 0 for exp sum
    x_safe = tl.where(mask, x, float('-inf'))
    m = tl.max(x_safe, 0)
    # exp(x - m); masked lanes contribute 0
    e = tl.exp(tl.where(mask, x - m, float('-inf')))
    e = tl.where(mask, e, 0.0)
    s = tl.sum(e, 0)
    log_s = tl.log(s)
    # log_softmax value per element
    ls = x - m - log_s
    ls = tl.where(mask, ls, 0.0)
    # product over valid elements
    # product of ls over masked-out should be identity 1; use where to set masked to 1
    prod_val = tl.prod(tl.where(mask, ls, 1.0), 0)
    tl.store(Out + row, prod_val)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty((B,), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _logsoftmax_prod_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
