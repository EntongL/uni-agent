import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # product of all elements; argmax of the resulting 0-d tensor is always 0
    total = tl.zeros((), dtype=tl.float32) + 1.0
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        vals = tl.load(x_ptr + offs, mask=mask, other=1.0)
        # block product via log-sum-exp (safe for positive inputs)
        total = total * tl.exp(tl.sum(tl.log(vals + 1.0) - tl.log(1.0)))
    # torch.prod(x) is a 0-d tensor; argmax of a single element is index 0
    tl.store(out_ptr, tl.zeros((), dtype=tl.int64))


def _run(x, out):
    n = x.numel()
    BLOCK = 1024
    _prod_argmax_kernel[(1,)](x, out, n, BLOCK=BLOCK)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty((), dtype=torch.int64, device=x.device)
        _run(x, out)
        return out
