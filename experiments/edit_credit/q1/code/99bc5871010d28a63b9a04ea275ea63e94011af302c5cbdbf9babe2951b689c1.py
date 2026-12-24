import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_kernel(X, Out, N, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, N, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(X + idx, mask=mask, other=1.0)
        acc *= vals
    result = tl.exp(tl.sum(tl.log(acc)))
    tl.store(Out, result)


@triton.jit
def _argmax_kernel(In, Out):
    v0 = tl.load(In)
    tl.store(Out, tl.zeros([1], dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        prod_out = torch.empty((), dtype=torch.float32, device=x.device)
        BLOCK = 128
        _prod_kernel[(1,)](x, prod_out, n, BLOCK=BLOCK)
        result = torch.zeros((), dtype=torch.int64, device=x.device)
        _argmax_kernel[(1,)](prod_out, result)
        return result
