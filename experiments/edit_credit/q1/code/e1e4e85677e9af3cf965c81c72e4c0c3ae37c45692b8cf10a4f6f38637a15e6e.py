import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_argmax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    total = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        vals = tl.load(x_ptr + idx, mask=mask, other=1.0)
        total = total * vals
    # x = torch.prod(x) is a 0-d tensor; argmax of a 0-d tensor is 0
    tl.store(out_ptr, tl.full((), 0, dtype=tl.int64))


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), dtype=torch.int64, device=x.device)
        n = x.numel()
        _prod_argmax_kernel[(1,)](x, out, n, BLOCK=256)
        return out
