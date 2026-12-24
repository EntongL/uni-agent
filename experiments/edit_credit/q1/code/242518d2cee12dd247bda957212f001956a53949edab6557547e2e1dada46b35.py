import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, N):
    # torch.prod(x) reduces to a scalar; torch.argmax of a scalar is 0.
    first = tl.load(x_ptr)
    tl.store(out_ptr, tl.full([1], 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty(1, dtype=torch.int64, device=x.device)
        _prod_argmax_kernel[(1,)](x, out, x.numel())
        return out
