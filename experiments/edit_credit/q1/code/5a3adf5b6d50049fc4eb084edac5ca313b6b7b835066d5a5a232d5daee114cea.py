import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(X, OUT, N, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        vals = tl.load(X + idx)
        total = total * vals
    # x = torch.prod(x) is a 0-dim scalar tensor; torch.argmax of a scalar -> 0
    tl.store(OUT, tl.zeros((), dtype=tl.int64))


def _run(x):
    x = x.contiguous()
    out = torch.empty((), dtype=torch.int64, device=x.device)
    n = x.numel()
    _prod_argmax_kernel[(1,)](x, out, n, BLOCK=256)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        return _run(x)
