import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _dbg_kernel(x_ptr, o_l2, o_ln, o_cos, o_cos2, n, B: tl.constexpr):
    i = tl.arange(0, B)
    m = i < n
    x = tl.load(x_ptr + i, mask=m)
    one = 1.0 + x
    l2 = tl.log2(one)
    ln = l2 * 1.4426950408889634
    c1 = tl.cos(ln)
    c2 = tl.cos(l2)
    tl.store(o_l2 + i, l2, mask=m)
    tl.store(o_ln + i, ln, mask=m)
    tl.store(o_cos + i, c1, mask=m)
    tl.store(o_cos2 + i, c2, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        o_l2 = torch.empty_like(x)
        o_ln = torch.empty_like(x)
        o_cos = torch.empty_like(x)
        o_cos2 = torch.empty_like(x)
        _dbg_kernel[(1,)](x, o_l2, o_ln, o_cos, o_cos2, n, B=16)
        # Return the raw log2(1+x) value. Golden is cos(log1p(x)).
        # If actual ~= golden/2 we learn nothing; instead we compare the
        # printed actual vs the known torch.log2(1+x) = [0.585, 1.0, 1.322].
        return o_l2
